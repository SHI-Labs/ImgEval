"""Shared helpers for generated image naming, format resolution and saving."""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

_SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = ("png", "jpeg", "jpg", "webp")
# A generated image records how it was made in its EXIF ImageDescription (GenerationRecord).
_EXIF_IMAGE_DESCRIPTION = 0x010E
_RECORD_PREFIX = "img_eval"


@dataclass(frozen=True)
class GenerationRecord:
    """What a generated image records about how it was made: ``img_eval inputs <sha256> settings <sha256> seed <n>``.

    ``inputs`` is the digest of the request (request type, prompt, input images), ``settings`` the fingerprint of the
    generation settings (``run_manifest.generation_fingerprint``) and ``seed`` the request's own seed. The last two
    are None for an image that records its inputs only.
    """

    inputs: str
    settings: str | None = None
    seed: int | None = None

    def encode(self) -> str:
        fields = (("inputs", self.inputs), ("settings", self.settings), ("seed", self.seed))
        return " ".join([_RECORD_PREFIX, *(f"{name} {value}" for name, value in fields if value is not None)])

    @classmethod
    def decode(cls, description: object) -> GenerationRecord | None:
        tokens = description.split() if isinstance(description, str) else []
        if len(tokens) < 3 or tokens[0] != _RECORD_PREFIX or len(tokens) % 2 == 0:
            return None
        fields = dict(zip(tokens[1::2], tokens[2::2]))
        if "inputs" not in fields:
            return None
        seed = fields.get("seed", "")
        return cls(inputs=fields["inputs"], settings=fields.get("settings"), seed=int(seed) if seed.isdigit() else None)


def generated_image_filename(prompt_id: str, sample_index: int, output_format: str) -> str:
    """Build deterministic generated image filename (``output_format``: the run's, validated with the config)."""
    return f"{prompt_id}-{sample_index}.{output_format}"


def generated_image_candidates(
    directory: Path,
    prompt_id: str,
    sample_index: int,
    preferred_output_format: str,
) -> list[Path]:
    """Return ordered generated image candidate paths for one prompt/sample: the preferred format's first."""
    extensions = [preferred_output_format]
    for extension in _SUPPORTED_IMAGE_EXTENSIONS:
        if extension not in extensions:
            extensions.append(extension)

    return [directory / f"{prompt_id}-{sample_index}.{extension}" for extension in extensions]


def resolve_generated_image_path(
    directory: Path,
    prompt_id: str,
    sample_index: int,
    preferred_output_format: str,
) -> Path | None:
    """Resolve first existing generated image path for one prompt/sample."""
    for path in generated_image_candidates(
        directory=directory,
        prompt_id=prompt_id,
        sample_index=sample_index,
        preferred_output_format=preferred_output_format,
    ):
        if path.exists():
            return path
    return None


def save_image_atomically(image: Image.Image, path: Path, record: GenerationRecord | None = None) -> None:
    """Atomically write ``image`` to ``path``, with ``record`` in its EXIF ImageDescription when given.

    Rename prevents interrupted writes from appearing as complete images on resume.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    options: dict[str, Any] = {}
    if record is not None:
        exif = Image.Exif()
        exif[_EXIF_IMAGE_DESCRIPTION] = record.encode()
        options["exif"] = exif.tobytes()
    try:
        image.save(temporary, format=Image.registered_extensions()[path.suffix.lower()], **options)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def recorded_generation(path: Path) -> GenerationRecord | None:
    """Read from a generated image's header how it was made, or None when it records nothing."""
    try:
        with Image.open(path) as image:
            # Image.getexif() would decode a PNG whose header has no EXIF.
            raw = image.info.get("exif")
        if not raw:
            return None
        exif = Image.Exif()
        exif.load(raw)
    except (OSError, SyntaxError, ValueError):
        return None
    return GenerationRecord.decode(exif.get(_EXIF_IMAGE_DESCRIPTION))


class BackgroundImageWriter:
    """Encode and save images on two background threads, with at most ``max_pending`` queued.

    ``submit`` surfaces prior write failures; ``flush`` waits and re-raises the first error.
    Exit flushes without masking an exception from the caller.
    """

    def __init__(self, max_pending: int) -> None:
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="img_eval-writer")
        self._slots = threading.BoundedSemaphore(max_pending)
        self._futures: list[Future[None]] = []
        self._lock = threading.Lock()
        self.written = 0
        # Track all-black outputs, including invalid model results and safety-filtered images.
        self.black: list[str] = []

    def __enter__(self) -> BackgroundImageWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._executor.shutdown(wait=True)
        if exc_type is None:
            self.flush()
            return
        for future in self._futures:
            if future.exception() is not None:
                logger.warning("Image write failed while handling another error: %s", future.exception())

    def submit(self, image: Image.Image, path: str | Path, record: GenerationRecord) -> None:
        still_running: list[Future[None]] = []
        for future in self._futures:
            if future.done():
                future.result()
            else:
                still_running.append(future)
        self._futures = still_running

        self._slots.acquire()
        try:
            future = self._executor.submit(self._save, image, Path(path), record)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        self._futures.append(future)

    def _save(self, image: Image.Image, path: Path, record: GenerationRecord) -> None:
        save_image_atomically(image, path, record)
        bands = image.convert("RGB").getextrema()
        with self._lock:
            self.written += 1
            if all(high == 0 for _, high in bands):
                self.black.append(path.name)

    def flush(self) -> None:
        futures, self._futures = self._futures, []
        for future in futures:
            future.result()
