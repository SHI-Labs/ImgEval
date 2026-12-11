"""Unified HuggingFace dataset loading helpers for benchmark plugins."""

from __future__ import annotations

import copy
import logging
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

from img_eval.utils.logging import redact_url_credentials


@dataclass(frozen=True)
class HuggingFaceDatasetSource:
    """One HuggingFace dataset source configuration."""

    dataset_id: str
    split: str
    config_name: str | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HuggingFaceDatasetSpec:
    """Normalized metadata for HuggingFace-backed benchmark datasets."""

    name: str
    source: HuggingFaceDatasetSource
    preserve_media_columns: tuple[str, ...] = ()


def _default_hf_dataset_cache_dir() -> Path:
    cache_override = os.getenv("HF_DATASETS_CACHE")
    if cache_override:
        return Path(cache_override).expanduser()

    hf_home = os.getenv("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "datasets"

    xdg_cache_home = os.getenv("XDG_CACHE_HOME")
    cache_base = Path(xdg_cache_home).expanduser() if xdg_cache_home else (Path.home() / ".cache")
    return cache_base / "huggingface" / "datasets"


def _effective_cache_dir(source: HuggingFaceDatasetSource, dataset_dir: str | None) -> Path:
    cache_dir_raw = source.kwargs.get("cache_dir")
    if cache_dir_raw is not None:
        return Path(str(cache_dir_raw)).expanduser()
    if dataset_dir is not None:
        return Path(dataset_dir).expanduser()
    return _default_hf_dataset_cache_dir()


def _parse_download_mode(datasets_mod: Any, raw_mode: Any) -> Any:
    download_mode_cls = datasets_mod.DownloadMode
    if raw_mode is None:
        return download_mode_cls.REUSE_DATASET_IF_EXISTS
    if isinstance(raw_mode, download_mode_cls):
        return raw_mode

    token = str(raw_mode).strip().upper()
    mapping = {
        "REUSE_DATASET_IF_EXISTS": download_mode_cls.REUSE_DATASET_IF_EXISTS,
        "REUSE_CACHE_IF_EXISTS": download_mode_cls.REUSE_CACHE_IF_EXISTS,
        "FORCE_REDOWNLOAD": download_mode_cls.FORCE_REDOWNLOAD,
    }
    try:
        return mapping[token]
    except KeyError as exc:
        supported = ", ".join(sorted(mapping))
        raise ValueError(f"Unsupported dataset download_mode={raw_mode!r}. Supported: {supported}") from exc


def _build_download_config(datasets_mod: Any, kwargs: dict[str, Any]) -> Any:
    download_config = datasets_mod.DownloadConfig()

    max_retries_raw = kwargs.pop("max_retries", 10)
    num_proc_raw = kwargs.pop("num_proc", 8)
    local_files_only_raw = kwargs.pop("local_files_only", False)

    download_config.max_retries = int(max_retries_raw)
    download_config.num_proc = int(num_proc_raw)
    download_config.local_files_only = bool(local_files_only_raw)
    return download_config


def _drop_media_columns(
    dataset_split: Any,
    datasets_mod: Any,
    preserve_media_columns: tuple[str, ...],
) -> Any:
    features = getattr(dataset_split, "features", None)
    if features is None:
        return dataset_split

    image_cls = datasets_mod.Image
    audio_cls = datasets_mod.Audio
    sequence_cls = datasets_mod.Sequence
    preserve = {column.strip() for column in preserve_media_columns if column.strip()}

    remove_columns: list[str] = []
    for column, feature in features.items():
        if column in preserve:
            continue
        if isinstance(feature, (image_cls, audio_cls)):
            remove_columns.append(column)
            continue
        if isinstance(feature, sequence_cls) and isinstance(getattr(feature, "feature", None), (image_cls, audio_cls)):
            remove_columns.append(column)

    if remove_columns:
        return dataset_split.remove_columns(remove_columns)
    return dataset_split


class BenchmarkRows:
    """Rows from a memory-mapped HF split, decoded only on access.

    ``dataset_limit`` decodes visited rows only; ``decode_image`` opens one image again when needed.
    """

    def __init__(self, split: Any) -> None:
        self._split = split
        self.image_columns = _image_columns(split)
        self._column_views: dict[str, Any] = {}
        self._stored_views: dict[str, Any] = {}
        self._arrow_views: dict[str, Any] = {}

    def decode_image(self, index: int, column: str, position: int | None = None) -> Any:
        """Decode one image of row ``index`` (``position`` indexes a list-of-images column) like ``rows[index]``."""
        view = self._column_views.get(column)
        if view is None:
            view = self._column_views[column] = self._split.select_columns([column])
        value = view[index][column]
        return value if position is None else value[position]

    def open_image(self, index: int, column: str) -> Any:
        """Re-open row ``index``'s image file in ``column`` from its stored bytes; pixels decode on first use.

        Equal to ``decode_image`` only when ``datasets`` returns the opened file unchanged (no EXIF rotation or mode
        conversion); callers check that on a decoded copy first.
        """
        view = self._stored_views.get(column)
        if view is None:
            import datasets

            view = self._split.select_columns([column]).cast_column(column, datasets.Image(decode=False))
            self._stored_views[column] = view
        stored = view[index][column]
        if stored.get("bytes") is None:
            return self.decode_image(index, column)
        return Image.open(BytesIO(stored["bytes"]))

    def stored_image(self, index: int, column: str, position: int | None = None) -> Any:
        """Row ``index``'s image file in ``column`` (``position`` indexes a list-of-images column) as stored: a buffer
        of its bytes, not decoded; None when the dataset stores only its path."""
        view = self._arrow_views.get(column)
        if view is None:
            view = self._arrow_views[column] = self._split.select_columns([column]).with_format("arrow")
        cell = view[index].column(column)[0]
        if position is not None:
            cell = cell[position]
        if not cell.is_valid or not cell["bytes"].is_valid:
            return None
        return cell["bytes"].as_buffer()

    def __len__(self) -> int:
        return len(self._split)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {str(key): value for key, value in self._split[index].items()}

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate rows in order, opening stored images lazily when that matches ``datasets`` decoding."""
        if not self.image_columns:
            for row in self._split:
                yield {str(key): value for key, value in row.items()}
            return
        features = self._split.features
        stored = self._split
        for column in self.image_columns:
            stored = stored.cast_column(column, _undecoded(features[column]))
        for row in stored:
            yield {
                str(key): _image_cell(value, features[key]) if key in self.image_columns else value
                for key, value in row.items()
            }


def _undecoded(feature: Any) -> Any:
    """An image column's feature (``Image``, or a list of them) with decoding off: its cells read as stored."""
    undecoded = copy.deepcopy(feature)
    image = undecoded[0] if isinstance(undecoded, list) else getattr(undecoded, "feature", undecoded)
    image.decode = False
    return undecoded


def _image_cell(value: Any, feature: Any) -> Any:
    """A stored image cell (or a list of them) opened like ``feature`` decodes it, without decoding when it can."""
    if value is None:
        return None
    if isinstance(value, list):
        item_feature = feature[0] if isinstance(feature, list) else feature.feature
        return [_image_cell(item, item_feature) for item in value]
    data = value.get("bytes")
    opened = _opened_like_datasets(data, feature.mode) if data is not None else None
    return opened if opened is not None else feature.decode_example(value)


def _opened_like_datasets(data: bytes, mode: str | None) -> Image.Image | None:
    """Open stored image bytes lazily if that matches ``Image.decode_example`` (EXIF orientation and mode)."""
    try:
        image = Image.open(BytesIO(data))
        if mode and mode != image.mode:
            return None
        if image.format == "PNG":
            # PngImageFile.getexif() decodes the pixels to look for EXIF or XMP after them: look in the bytes instead.
            if b"eXIf" in data or b"XML:com.adobe.xmp" in data:
                return None
        elif image.getexif().get(ExifTags.Base.Orientation) is not None:
            return None
    except Exception:
        return None
    return image


def _image_columns(split: Any) -> tuple[str, ...]:
    """Columns that decode to PIL images (``Image`` or a list of ``Image``)."""
    features = getattr(split, "features", None)
    if features is None:
        return ()
    import datasets

    def _is_image(feature: Any) -> bool:
        if isinstance(feature, datasets.Image):
            return True
        if isinstance(feature, list):
            return bool(feature) and isinstance(feature[0], datasets.Image)
        # The feature is Sequence(Image()) or List(Image()), depending on the datasets version.
        return type(feature).__name__ in {"Sequence", "List", "LargeList"} and isinstance(
            getattr(feature, "feature", None), datasets.Image
        )

    return tuple(str(column) for column, feature in features.items() if _is_image(feature))


def _hub_http_failure(exc: BaseException) -> str | None:
    """The rate limit (HTTP 429) or server error (5xx) the Hub answered with on the way to ``exc``, if it did.

    When a request to the Hub fails, ``datasets`` looks for the dataset in its cache, and what it then raises ends,
    one way or another, with that search: "Dataset ... is not cached" for a dataset that was never downloaded. The
    HTTP reply is among the exceptions raised on the way (causes and contexts, the suppressed ones too), so all of
    them are searched. Other 4xx replies do not count: a 404 is how the library learns that a repository has no
    dataset card or no loading script, and it precedes failures it did not cause.
    """
    seen: set[int] = set()
    chain: list[BaseException | None] = [exc]
    for current in chain:
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        response = getattr(current, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and (status == 429 or status >= 500):
            reason = getattr(response, "reason_phrase", None) or getattr(response, "reason", None) or ""
            url = redact_url_credentials(str(getattr(response, "url", "") or "a request"))
            advice = " (a rate limit: run again later)" if status == 429 else ""
            return f"The Hugging Face Hub answered HTTP {status} {reason}{advice} for {url}".replace("  ", " ")
        chain += [current.__cause__, current.__context__]
    return None


def _load_split(
    spec: HuggingFaceDatasetSpec,
    dataset_dir: str | None,
    logger: logging.Logger,
) -> Any:
    import datasets

    source = spec.source
    kwargs = dict(source.kwargs)
    cache_dir = str(_effective_cache_dir(source=source, dataset_dir=dataset_dir))
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    load_from_disk = bool(kwargs.pop("load_from_disk", False))
    download_mode = _parse_download_mode(datasets_mod=datasets, raw_mode=kwargs.pop("download_mode", None))
    download_config = _build_download_config(datasets_mod=datasets, kwargs=kwargs)
    if _pinned_commit(source.kwargs.get("revision")) is not None:
        # Read from the cache files, whatever datasets.config.IN_MEMORY_MAX_SIZE says: they tell the revision loaded.
        kwargs.setdefault("keep_in_memory", False)

    if load_from_disk:
        logger.info(
            "Loading %s dataset=%s split=%s (source=load_from_disk)",
            spec.name,
            source.dataset_id,
            source.split,
        )
        try:
            loaded = datasets.load_from_disk(dataset_path=source.dataset_id)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load dataset from disk path '{source.dataset_id}' for benchmark '{spec.name}'."
            ) from exc

        if isinstance(loaded, datasets.DatasetDict):
            if source.split not in loaded:
                available = sorted(str(key) for key in loaded)
                raise ValueError(
                    f"Dataset loaded from disk at '{source.dataset_id}' does not contain split {source.split!r}. "
                    f"Available splits: {available}"
                )
            dataset_split = loaded[source.split]
        else:
            dataset_split = loaded
    else:
        logger.info(
            "Loading %s dataset=%s split=%s (source=huggingface cache_dir=%s)",
            spec.name,
            source.dataset_id,
            source.split,
            cache_dir,
        )
        try:
            dataset_split = datasets.load_dataset(
                path=source.dataset_id,
                name=source.config_name,
                split=source.split,
                cache_dir=cache_dir,
                download_mode=download_mode,
                download_config=download_config,
                **kwargs,
            )
        except Exception as exc:
            failure = RuntimeError(
                f"Failed to load HuggingFace dataset '{source.dataset_id}' split='{source.split}' "
                f"for benchmark '{spec.name}'."
            )
            http_failure = _hub_http_failure(exc)
            if http_failure is None:
                raise failure from exc
            # The Hub's reply is the cause to report, not the cache miss the library's own chain ends with.
            raise failure from ConnectionError(http_failure)
        check_pinned_revision(dataset_split, dataset_id=source.dataset_id, revision=source.kwargs.get("revision"))
        loaded_from = _commit_directory(dataset_split)
        if loaded_from is not None:
            logger.info("Loaded %s dataset=%s revision=%s", spec.name, source.dataset_id, loaded_from.name)

    return _drop_media_columns(
        dataset_split=dataset_split,
        datasets_mod=datasets,
        preserve_media_columns=spec.preserve_media_columns,
    )


_COMMIT_SHA = re.compile(r"[0-9a-f]{40}", re.IGNORECASE)


def _pinned_commit(revision: Any) -> str | None:
    """The commit a ``revision`` pins a dataset to: None without a revision, and for a branch or a tag, which name
    no single commit."""
    return revision.lower() if isinstance(revision, str) and _COMMIT_SHA.fullmatch(revision) else None


def _commit_directory(dataset_split: Any) -> Path | None:
    """The cache directory a split was read from, when it is named after a commit: the revision that was loaded.

    ``datasets`` returns no revision with a split. It prepares a Hub dataset in the cache directory
    ``<namespace>___<name>/<config>/<version>/<hash>/`` (``DatasetBuilder._relative_data_dir``), where the builder's
    ``hash`` is the commit the Hub resolved the requested revision to (``load.py``) or, when the Hub did not answer,
    the name of the cache directory the library fell back to (its ``cache`` builder); ``Dataset.cache_files`` lists
    the Arrow files that were read from that directory. A local dataset's directory is named after a hash of its
    files, and a split loaded into memory has no cache files: None for both.
    """
    files = [str(entry.get("filename", "")) for entry in getattr(dataset_split, "cache_files", None) or []]
    directories = {Path(name).parent for name in files if name}
    if len(directories) != 1:
        return None
    (directory,) = directories
    return directory if _COMMIT_SHA.fullmatch(directory.name) else None


def check_pinned_revision(dataset_split: Any, dataset_id: str, revision: Any) -> None:
    """Fail unless the split ``datasets.load_dataset`` returned is of the commit that ``revision`` pins it to.

    When the Hub cannot serve the revision asked for (offline mode, no connection, a rate limit or another error),
    ``datasets`` loads the most recently modified entry of its cache instead, whatever its revision, and only warns.
    A ``revision`` that is not a full commit hash (none, a branch, a tag) is not checked. Load a pinned dataset with
    ``keep_in_memory=False``: the revision is read from the cache files of the split.
    """
    pinned = _pinned_commit(revision)
    if pinned is None:
        return
    directory = _commit_directory(dataset_split)
    if directory is not None and directory.name.lower() == pinned:
        return
    pin = f"Dataset {dataset_id} is pinned to revision {pinned}"
    if directory is None:
        files = [str(entry.get("filename", "")) for entry in getattr(dataset_split, "cache_files", None) or []]
        reason = (
            f"its cache files ({', '.join(files[:2])}) are not in a directory named after a commit, as those of a "
            "Hub dataset are. A local dataset and a dataset with a loading script take no pin: remove the revision. "
            "A cache entry written by datasets before 2.15 is reused whatever the revision: remove the entry"
            if files
            else "it was loaded into memory and has no cache files (remove keep_in_memory from dataset.kwargs)"
        )
        raise RuntimeError(
            f"{pin}, but img_eval cannot tell which revision was loaded, so the pin cannot be enforced: {reason}."
        )
    pinned_entry = directory.with_name(pinned)
    advice = (
        f"The pinned revision is in the cache too ({pinned_entry}): run with a connection to the Hub, or remove the "
        f"entry {directory}."
        if pinned_entry.is_dir()
        else "The pinned revision is not in the cache: run with a connection to the Hub, which downloads it (the "
        f"stale entry {directory} can be removed)."
    )
    raise RuntimeError(
        f"{pin}, but revision {directory.name} was loaded from the dataset cache. When the Hugging Face Hub cannot "
        "serve the revision asked for (offline mode, no connection, a rate limit or another error), the datasets "
        f"library loads the most recently modified cache entry instead. {advice}"
    )


def load_dataset(
    spec: HuggingFaceDatasetSpec,
    dataset_dir: str | None,
    logger: logging.Logger,
) -> BenchmarkRows:
    """Download/prepare the split if needed and return its rows (decoded lazily, one row per access)."""
    return BenchmarkRows(_load_split(spec=spec, dataset_dir=dataset_dir, logger=logger))
