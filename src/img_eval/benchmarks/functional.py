"""Runtime adapter for config-driven benchmarks."""

from __future__ import annotations

import functools
import inspect
import logging
import random
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from PIL import Image, ImageFile

from img_eval.benchmarks.base import (
    BaseImageBenchmark,
    BenchmarkDataset,
    BenchmarkEvaluationArtifacts,
    BenchmarkEvaluationRequests,
    GenerationItem,
    GenerationPlan,
    PreparedBenchmarkEvaluation,
    is_scored,
    item_prompt,
    item_sample_id,
)
from img_eval.benchmarks.dataset_io import BenchmarkRows, HuggingFaceDatasetSource, HuggingFaceDatasetSpec
from img_eval.benchmarks.dataset_io import load_dataset as load_benchmark_dataset
from img_eval.benchmarks.manager import BenchmarkTaskSpec
from img_eval.benchmarks.reward_utils import reward_aggregate_results, reward_process_results
from img_eval.evaluators.mllm.base import BaseScorer, ScoringRequest, ScoringResponse
from img_eval.runtime_types import (
    ConditioningImage,
    DatasetImageRef,
    GeneratedImageRef,
    PreviousTurnOutput,
)
from img_eval.utils.images import resolve_generated_image_path
from img_eval.utils.io import first_non_finite

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _DocEntry:
    doc_index: int
    doc: dict[str, Any]  # dataset images replaced by _StoredImage; hooks get them via _dataset_images_attached
    subset: str
    samples: list[GenerationItem]  # one per turn of the doc's generation plan
    judged: bool = True  # False: generated but, by the benchmark's design, not judged (its doc_is_judged hook)


@dataclass(frozen=True)
class _StoredImage:
    """Dataset image reference reopened for each hook call so plans do not retain decoded pixels."""

    index: int
    column: str
    position: int | None = None
    # datasets returned the stored file unchanged, so re-opening it without decoding gives the same image
    lazy: bool = False


@dataclass(frozen=True)
class _OriginalImage:
    """Decoded dataset image captured before ``doc_to_generation_plan`` can mutate its row."""

    image: Image.Image
    column: str
    position: int | None
    size: tuple[int, int]
    mode: str

    def unchanged(self) -> bool:
        return self.image.size == self.size and self.image.mode == self.mode


def _open_stored_images(rows: BenchmarkRows, value: Any) -> Any:
    if isinstance(value, _StoredImage):
        if value.lazy and value.position is None:
            return rows.open_image(value.index, value.column)
        return rows.decode_image(value.index, value.column, value.position)
    if isinstance(value, list) and any(isinstance(item, _StoredImage) for item in value):
        return [_open_stored_images(rows, item) for item in value]
    return value


@dataclass(frozen=True)
class _ScoringRequestMeta:
    doc_index: int
    sample_index: int
    request_index: int


@dataclass
class _EvalSampleInstance:
    """One evaluated sample of a doc (one image per prompt): its image paths and its (request index, response)s."""

    image_paths: list[str]
    resps: list[tuple[int, ScoringResponse]] = field(default_factory=list)


class _HookExecutionError(RuntimeError):
    """Raised when a benchmark hook fails with structured debug payload."""

    def __init__(self, message: str, debug_payload: dict[str, Any]) -> None:
        super().__init__(message)
        self.debug_payload = debug_payload


def _callable_location(fn: Any) -> str:
    module = getattr(fn, "__module__", "<unknown>")
    qualname = getattr(fn, "__qualname__", getattr(fn, "__name__", type(fn).__name__))
    label = f"{module}.{qualname}"

    try:
        file_path = inspect.getsourcefile(fn) or inspect.getfile(fn)
        _, start_line = inspect.getsourcelines(fn)
    except Exception:
        return label

    return f"{label} ({file_path}:{start_line})"


def _preview_payload(value: Any, max_chars: int = 280) -> str:
    text = repr(value).replace("\n", "\\n")
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}..."


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _report_process_results_failures(failures: list[_HookExecutionError], num_docs: int) -> None:
    """Report docs whose ``process_results`` fails; fail if no docs can be scored."""
    if len(failures) == num_docs:
        raise failures[0]
    for exc in failures[:3]:
        cause = exc.__cause__ or exc
        logger.error("%s: %s: %s", exc, type(cause).__name__, cause)
    logger.error(
        "process_results failed for %d/%d docs; they are left out of the scores (summary: num_process_results_failed, "
        "results.jsonl: process_results_error)",
        len(failures),
        num_docs,
    )


def _check_reward_failures(responses: list[ScoringResponse]) -> None:
    """Reward requests that failed are left out of the scores; with none scored, the benchmark fails."""
    failed = [response for response in responses if response.score is None]
    if not failed:
        return
    first_error = next((response.error for response in failed if response.error), "no score in the reply")
    if len(failed) == len(responses):
        raise RuntimeError(f"All {len(responses)} reward requests failed; first error: {first_error}")
    logger.warning(
        "%d/%d reward requests failed and are left out of the scores (summary: num_samples_failed); first error: %s",
        len(failed),
        len(responses),
        first_error,
    )


def _invoke_user_callable(fn: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if not callable(fn):
        raise TypeError(f"Expected callable, received {type(fn).__name__}")

    signature = inspect.signature(fn)
    parameters = signature.parameters
    accepts_var_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values())

    filtered_kwargs: dict[str, Any] = {}
    if accepts_var_kwargs:
        filtered_kwargs = dict(kwargs)
    else:
        for key, value in kwargs.items():
            if key in parameters:
                filtered_kwargs[key] = value

    return fn(*args, **filtered_kwargs)


def _normalize_generation_plan(raw_plan: Any, benchmark_name: str, doc_index: int) -> list[dict[str, Any]]:
    """Validate the turns returned by ``doc_to_generation_plan``.

    Each turn needs a ``prompt`` string and may provide ``images``: PIL images, paths or
    ``PreviousTurnOutput``. An empty list skips the document.
    """
    if not isinstance(raw_plan, list):
        raise TypeError(
            f"Benchmark '{benchmark_name}' doc_to_generation_plan must return list[dict]. "
            f"Got {type(raw_plan).__name__} for doc_index={doc_index}."
        )

    turns: list[dict[str, Any]] = []
    for turn_index, item in enumerate(raw_plan):
        if not isinstance(item, dict):
            raise TypeError(
                f"Benchmark '{benchmark_name}' doc_to_generation_plan list items must be dict. "
                f"Got {type(item).__name__} for doc_index={doc_index} turn_index={turn_index}."
            )
        prompt = str(item.get("prompt", "")).strip()
        if not prompt:
            continue
        images = item.get("images", [])
        if images is None:
            images = []
        if not isinstance(images, list):
            images = [images]
        turns.append({"prompt": prompt, "images": images})
    return turns


def _extract_sample_id(doc_index: int, prompt_index: int, num_prompts: int) -> str:
    """Return deterministic sample id from document order and prompt index."""
    base = f"doc-{doc_index:06d}"
    if num_prompts == 1:
        return base
    return f"{base}_p{prompt_index:02d}"


def _extract_subset(doc: dict[str, Any]) -> str:
    """The doc's ``subset`` column as a label; "default" without one."""
    raw_value = doc.get("subset")
    return (str(raw_value).strip() if raw_value is not None else "") or "default"


def _resolve_relative_image_path(image: Any, base_dir: Path) -> Any:
    """Resolve paths found under the benchmark directory; leave other paths and images unchanged.

    Unresolved relative paths remain relative to the working directory.
    """
    if not isinstance(image, str) or not image or "://" in image or image.startswith("data:"):
        return image
    path = Path(image).expanduser()
    if path.is_absolute():
        return image
    candidate = base_dir / path
    return str(candidate.resolve()) if candidate.exists() else image


def _resolve_payload_image_paths(payload: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Return ``payload`` with relative ``image_path`` message parts resolved by ``_resolve_relative_image_path``."""
    resolved_messages: list[Any] = []
    for message in payload["messages"]:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            content = [
                {**part, "image_path": _resolve_relative_image_path(part.get("image_path"), base_dir)}
                if isinstance(part, dict) and part.get("type") == "image_path"
                else part
                for part in content
            ]
            message = {**message, "content": content}
        resolved_messages.append(message)
    return {**payload, "messages": resolved_messages}


def _normalize_request_payloads(
    raw_payload: Any,
    benchmark_name: str,
    doc_index: int,
    sample_index: int,
) -> list[dict[str, Any]]:
    if raw_payload is None:
        return []

    if isinstance(raw_payload, dict):
        candidates = [raw_payload]
    elif isinstance(raw_payload, list):
        candidates = list(raw_payload)
    else:
        raise TypeError(
            f"Benchmark '{benchmark_name}' process_request must return dict or list[dict]. "
            f"Got {type(raw_payload).__name__} for doc_index={doc_index} sample_index={sample_index}."
        )

    normalized: list[dict[str, Any]] = []
    for payload in candidates:
        if not isinstance(payload, dict):
            raise TypeError(
                f"Benchmark '{benchmark_name}' process_request returned non-dict payload for "
                f"doc_index={doc_index} sample_index={sample_index}: {type(payload).__name__}."
            )

        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise ValueError(
                f"Benchmark '{benchmark_name}' process_request payload must include list-valued 'messages' "
                f"for doc_index={doc_index} sample_index={sample_index}."
            )
        normalized.append(dict(payload))

    return normalized


class FunctionalBenchmarkPipeline(BaseImageBenchmark):
    """Benchmark runtime driven by ``benchmark.yaml`` + ``utils.py``."""

    def __init__(
        self,
        dataset_dir: str | None,
        spec: BenchmarkTaskSpec,
        benchmark_args: dict[str, Any] | None,
        model_name: str,
        dataset_limit: int,
        images_per_prompt: int,
        preferred_output_format: str,
        eval_random_sample: bool = False,
    ) -> None:
        super().__init__(dataset_dir=dataset_dir)
        self.spec = spec
        self.name = spec.name
        self.benchmark_args = dict(benchmark_args or {})
        self.model_name = model_name
        self.dataset_limit = int(dataset_limit)
        self.images_per_prompt = int(images_per_prompt)
        self.preferred_output_format = preferred_output_format
        self.eval_random_sample = bool(eval_random_sample)

        if self.dataset_limit < -1:
            raise ValueError(f"dataset_limit must be >= -1, got {self.dataset_limit}")
        if self.images_per_prompt <= 0:
            raise ValueError(f"images_per_prompt must be >= 1, got {self.images_per_prompt}")

        dataset_cfg = self.spec.dataset
        self._hf_dataset_spec = HuggingFaceDatasetSpec(
            name=self.name,
            source=HuggingFaceDatasetSource(
                dataset_id=dataset_cfg.path,
                config_name=dataset_cfg.name,
                split=dataset_cfg.split,
                kwargs=dict(dataset_cfg.kwargs),
            ),
            preserve_media_columns=tuple(dataset_cfg.preserve_media_columns),
        )

        self._rows: BenchmarkRows | None = None

    def _context(self, image_dir: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "benchmark": self.name,
            "benchmark_args": dict(self.benchmark_args),
            "model_name": self.model_name,
            "dataset_limit": self.dataset_limit,
            "images_per_prompt": self.images_per_prompt,
            "eval_random_sample": self.eval_random_sample,
        }
        if image_dir is not None:
            payload["image_dir"] = image_dir
        return payload

    def _load_rows(self) -> BenchmarkRows:
        if self._rows is None:
            self._rows = load_benchmark_dataset(spec=self._hf_dataset_spec, dataset_dir=self.dataset_dir, logger=logger)
        return self._rows

    def ensure_dataset(self) -> None:
        """Download and prepare the dataset split if needed; rows are decoded later, only when visited."""
        self._load_rows()

    def build_generation_plan(self) -> GenerationPlan:
        subset_to_samples: dict[str, list[GenerationItem]] = {}
        for doc_entry in self._iter_doc_entries():
            subset_to_samples.setdefault(doc_entry.subset, []).extend(doc_entry.samples)
        return GenerationPlan(subset_to_samples=subset_to_samples)

    def _original_dataset_images(self, doc: dict[str, Any]) -> dict[int, _OriginalImage]:
        """Record the doc's dataset images by identity before any hook can change them."""
        rows = self._rows
        if not isinstance(rows, BenchmarkRows):
            return {}
        originals: dict[int, _OriginalImage] = {}
        for column in rows.image_columns:
            value = doc.get(column)
            slots = [(None, value)] if isinstance(value, Image.Image) else list(enumerate(value or ()))
            for position, item in slots:
                if isinstance(item, Image.Image):
                    originals[id(item)] = _OriginalImage(item, column, position, item.size, item.mode)
        return originals

    def _dataset_image_ref(self, image: Any, doc_index: int, originals: dict[int, _OriginalImage]) -> Any:
        """A ref that decodes ``image`` again when a batch needs it, if it is an unchanged dataset image of the doc."""
        original = originals.get(id(image))
        if original is None or original.image is not image or not original.unchanged():
            return None
        rows = cast(BenchmarkRows, self._rows)
        return DatasetImageRef(
            load=functools.partial(rows.decode_image, doc_index, original.column, original.position),
            stored=functools.partial(rows.stored_image, doc_index, original.column, original.position),
        )

    def _load_doc_samples(
        self,
        doc: dict[str, Any],
        doc_index: int,
        originals: dict[int, _OriginalImage],
    ) -> tuple[list[GenerationItem], str]:
        """The doc's generation items, one per turn of its plan (none for an empty plan), and its subset."""
        default_subset = _extract_subset(doc)
        if self.spec.doc_to_generation_plan is None:
            raise RuntimeError(f"Benchmark '{self.name}' has no generation hook")

        hook = self.spec.doc_to_generation_plan
        hook_location = _callable_location(hook)
        try:
            raw_plan_payload = _invoke_user_callable(
                hook,
                args=(doc,),
                kwargs={
                    "benchmark_args": dict(self.benchmark_args),
                    "context": self._context(),
                },
            )
        except Exception as exc:
            debug_payload = {
                "hook": "doc_to_generation_plan",
                "hook_location": hook_location,
                "benchmark": self.name,
                "doc_index": doc_index,
                "doc_keys": sorted(str(key) for key in doc),
            }
            raise _HookExecutionError(
                f"Benchmark hook failed: doc_to_generation_plan callable={hook_location} doc_index={doc_index}",
                debug_payload=debug_payload,
            ) from exc

        turns = _normalize_generation_plan(raw_plan_payload, benchmark_name=self.name, doc_index=doc_index)
        base_sample_id = str(doc.get("sample_id", "")).strip()
        num_turns = len(turns)
        samples: list[GenerationItem] = []

        for turn_index, turn in enumerate(turns):
            if base_sample_id:
                sample_id = f"{base_sample_id}__turn{turn_index + 1:02d}" if num_turns > 1 else base_sample_id
            else:
                sample_id = _extract_sample_id(
                    doc_index=doc_index, prompt_index=turn_index, num_prompts=num_turns
                )

            conditioning_images: list[ConditioningImage] = []
            for image_index, image in enumerate(turn["images"]):
                if image is None:
                    raise ValueError(
                        f"Benchmark '{self.name}' doc_to_generation_plan returned a null image for "
                        f"doc_index={doc_index} turn_index={turn_index} image_index={image_index}."
                    )
                if isinstance(image, PreviousTurnOutput):
                    ref_turn = image.turn
                    if ref_turn == -1:
                        ref_turn = turn_index - 1
                    if ref_turn < 0 or ref_turn >= turn_index:
                        raise ValueError(
                            f"Benchmark '{self.name}' doc_to_generation_plan: "
                            f"PreviousTurnOutput(turn={image.turn}) at turn_index={turn_index} "
                            f"is invalid for doc_index={doc_index}. "
                            f"Must reference an earlier turn (0..{turn_index - 1})."
                        )
                    previous = GeneratedImageRef(sample_id=item_sample_id(samples[ref_turn]))
                    conditioning_images.append(ConditioningImage(role="previous_result", image=previous))
                else:
                    # A plan image that is one of the doc's own dataset images is kept as a ref, not decoded.
                    ref = self._dataset_image_ref(image, doc_index, originals)
                    if ref is None:
                        ref = _resolve_relative_image_path(image, self.spec.yaml_path.parent)
                    conditioning_images.append(ConditioningImage(role="source", image=ref))

            samples.append(
                {
                    "sample_id": sample_id,
                    "prompt": turn["prompt"],
                    "subset": default_subset,
                    "request_type": "edit_image" if turn["images"] else "generate_image",
                    "conditioning_images": tuple(conditioning_images),
                    "metadata": {"doc_index": doc_index, "prompt_index": turn_index, "prompt_count": num_turns},
                }
            )
        return samples, default_subset

    def _iter_doc_entries(self) -> Iterator[_DocEntry]:
        """Yield nonempty plans in dataset order up to ``dataset_limit``, decoding only visited rows.

        A run without a single document is an error: it has nothing to generate or score.
        """
        if self.dataset_limit == 0:
            raise ValueError(
                f"Benchmark '{self.name}' has no document to run: dataset_limit is 0. Set evaluation.dataset_limit "
                "to -1 (every document) or to the number of documents to run."
            )
        kept = num_rows = 0
        for doc_index, doc in enumerate(self._load_rows()):
            num_rows += 1
            originals = self._original_dataset_images(doc)
            samples, subset = self._load_doc_samples(doc=doc, doc_index=doc_index, originals=originals)
            if not samples:
                continue

            judged = self._doc_is_judged(doc, doc_index)
            yield _DocEntry(
                doc_index=doc_index,
                doc=self._detach_dataset_images(doc, doc_index, originals),
                subset=subset,
                samples=samples,
                judged=judged,
            )
            kept += 1
            if self.dataset_limit >= 0 and kept >= self.dataset_limit:
                break
        if not kept:
            raise ValueError(self._no_document_message(num_rows))

    def _doc_is_judged(self, doc: dict[str, Any], doc_index: int) -> bool:
        """Whether a judge scores the document: False where the benchmark's ``doc_is_judged`` hook says it is only
        generated (ImgEdit's multi-turn documents, which its authors judge by hand)."""
        hook = self.spec.doc_is_judged
        if hook is None:
            return True
        try:
            return bool(
                _invoke_user_callable(
                    hook, args=(doc,), kwargs={"benchmark_args": dict(self.benchmark_args), "context": self._context()}
                )
            )
        except Exception as exc:
            location = _callable_location(hook)
            raise _HookExecutionError(
                f"Benchmark hook failed: doc_is_judged callable={location} doc_index={doc_index}",
                debug_payload={
                    "hook": "doc_is_judged",
                    "hook_location": location,
                    "benchmark": self.name,
                    "doc_index": doc_index,
                    "doc_keys": sorted(str(key) for key in doc),
                },
            ) from exc

    def _no_document_message(self, num_rows: int) -> str:
        """Why the run has no document, naming the benchmark_args that differ from the benchmark's own."""
        if not num_rows:
            return f"Benchmark '{self.name}' has no document to run: its dataset has no rows."
        defaults = self.spec.benchmark_args
        changed = {
            key: value for key, value in self.benchmark_args.items() if key not in defaults or defaults[key] != value
        }
        if changed:
            values = ", ".join(f"{key}={value!r}" for key, value in changed.items())
            args = f"benchmark_args {values} (the others are the benchmark's defaults)"
        else:
            args = f"the benchmark's default benchmark_args {self.benchmark_args!r}"
        return (
            f"Benchmark '{self.name}' selects no document: doc_to_generation_plan returned an empty plan for each of "
            f"the {num_rows} rows of its dataset with {args}. Check these values against the names the benchmark "
            f"knows ({self.spec.yaml_path})."
        )

    def _detach_dataset_images(
        self,
        doc: dict[str, Any],
        doc_index: int,
        originals: dict[int, _OriginalImage],
    ) -> dict[str, Any]:
        """Replace unchanged dataset images with ``_StoredImage`` refs so retained docs hold no decoded pixels.

        Keep images replaced by a hook.
        """

        def stored(item: Any, column: str, position: int | None) -> Any:
            original = originals.get(id(item))
            if (
                original is None
                or original.image is not item
                or (original.column, original.position) != (column, position)
                or not original.unchanged()
            ):
                return item
            lazy = position is None and isinstance(item, ImageFile.ImageFile)
            return _StoredImage(doc_index, column, position, lazy=lazy)

        detached = dict(doc)
        rows = self._rows
        if not isinstance(rows, BenchmarkRows):
            return detached
        for column in rows.image_columns:
            value = detached.get(column)
            if isinstance(value, Image.Image):
                detached[column] = stored(value, column, None)
            elif isinstance(value, list):
                detached[column] = [stored(item, column, position) for position, item in enumerate(value)]
        return detached

    @contextmanager
    def _dataset_images_attached(self, doc: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Attach freshly opened dataset images for one hook call, then restore unchanged refs."""
        rows = self._rows
        swapped: dict[str, tuple[Any, Any, list[Any] | None]] = {}
        if isinstance(rows, BenchmarkRows):
            for column, value in list(doc.items()):
                opened = _open_stored_images(rows, value)
                if opened is not value:
                    # A list's elements as opened: the hook may replace one in place (the list stays the same object).
                    swapped[column] = (value, opened, list(opened) if isinstance(opened, list) else None)
                    doc[column] = opened
        try:
            yield doc
        finally:
            for column, (stored, opened, opened_items) in swapped.items():
                if doc.get(column) is not opened:
                    continue  # the hook replaced the whole value: keep it
                if opened_items is None:
                    doc[column] = stored
                elif len(opened) == len(opened_items):
                    # Elements still as opened go back to refs; the ones the hook replaced stay.
                    doc[column] = [
                        ref if now is was else now for ref, was, now in zip(stored, opened_items, opened)
                    ]

    def load_dataset(self) -> BenchmarkDataset:
        doc_entries = list(self._iter_doc_entries())
        samples = [sample for doc_entry in doc_entries for sample in doc_entry.samples]
        return BenchmarkDataset(samples=samples, metadata={"doc_entries": doc_entries})

    def _resolve_doc_generated_paths(
        self,
        image_dir: str,
        doc_entry: _DocEntry,
    ) -> tuple[list[list[str]], int]:
        image_dir_path = Path(image_dir)

        image_paths_by_sample: list[list[str]] = []
        missing_images = 0
        for sample_index in range(self.images_per_prompt):
            sample_image_paths: list[str] = []
            for sample in doc_entry.samples:
                resolved = resolve_generated_image_path(
                    directory=image_dir_path,
                    prompt_id=item_sample_id(sample),
                    sample_index=sample_index,
                    preferred_output_format=self.preferred_output_format,
                )
                if resolved is None:
                    missing_images += 1
                    continue
                sample_image_paths.append(str(resolved))

            if len(sample_image_paths) == len(doc_entry.samples):
                image_paths_by_sample.append(sample_image_paths)

        return image_paths_by_sample, missing_images

    def _select_eval_image_paths_by_sample(self, image_paths_by_sample: list[list[str]]) -> list[list[str]]:
        if not self.eval_random_sample:
            return [list(paths) for paths in image_paths_by_sample]

        selected_sample_index = random.randrange(len(image_paths_by_sample))
        return [list(image_paths_by_sample[selected_sample_index])]

    def _build_default_scoring_requests(
        self,
        doc_entry: _DocEntry,
        sample_image_paths: list[str],
    ) -> list[dict[str, Any]]:
        """Build one scoring request per (prompt, image) pair for RM evaluation."""
        requests: list[dict[str, Any]] = []
        for sample, image_path in zip(doc_entry.samples, sample_image_paths):
            content = [{"type": "image_path", "image_path": image_path}, {"type": "text", "text": item_prompt(sample)}]
            requests.append({"messages": [{"role": "user", "content": content}]})
        return requests

    def _build_doc_scoring_requests(
        self,
        doc_entry: _DocEntry,
        image_paths_by_sample: list[list[str]],
        image_dir: str,
        use_default_requests: bool,
    ) -> tuple[list[ScoringRequest], dict[str, _ScoringRequestMeta]]:
        requests: list[ScoringRequest] = []
        metadata: dict[str, _ScoringRequestMeta] = {}
        use_hook = not use_default_requests and self.spec.process_request is not None
        # One opening per doc: all its samples' requests share the images (the judge then encodes each once).
        with self._dataset_images_attached(doc_entry.doc) if use_hook else nullcontext(doc_entry.doc) as doc:
            self._append_doc_scoring_requests(
                doc, doc_entry, image_paths_by_sample, image_dir, use_hook, requests, metadata
            )
        return requests, metadata

    def _append_doc_scoring_requests(
        self,
        doc: dict[str, Any],
        doc_entry: _DocEntry,
        image_paths_by_sample: list[list[str]],
        image_dir: str,
        use_hook: bool,
        requests: list[ScoringRequest],
        metadata: dict[str, _ScoringRequestMeta],
    ) -> None:
        for sample_index, sample_image_paths in enumerate(image_paths_by_sample):
            if use_hook:
                process_request_location = _callable_location(self.spec.process_request)
                try:
                    raw_payload = _invoke_user_callable(
                        self.spec.process_request,
                        args=(doc, list(sample_image_paths)),
                        kwargs={
                            "benchmark_args": dict(self.benchmark_args),
                            "context": self._context(image_dir=image_dir),
                        },
                    )
                except Exception as exc:
                    debug_payload = {
                        "hook": "process_request",
                        "hook_location": process_request_location,
                        "benchmark": self.name,
                        "doc_index": doc_entry.doc_index,
                        "sample_ids": [item_sample_id(sample) for sample in doc_entry.samples],
                        "sample_index": sample_index,
                        "image_paths": list(sample_image_paths),
                        "prompt_preview": _preview_payload([item_prompt(sample) for sample in doc_entry.samples]),
                    }
                    raise _HookExecutionError(
                        (
                            "Benchmark hook failed: process_request "
                            f"callable={process_request_location} doc_index={doc_entry.doc_index} "
                            f"sample_index={sample_index} "
                            f"sample_ids={[item_sample_id(sample) for sample in doc_entry.samples]}"
                        ),
                        debug_payload=debug_payload,
                    ) from exc
            else:
                raw_payload = self._build_default_scoring_requests(
                    doc_entry=doc_entry,
                    sample_image_paths=list(sample_image_paths),
                )

            payloads = [
                _resolve_payload_image_paths(payload, self.spec.yaml_path.parent)
                for payload in _normalize_request_payloads(
                    raw_payload,
                    benchmark_name=self.name,
                    doc_index=doc_entry.doc_index,
                    sample_index=sample_index,
                )
            ]
            for request_index, payload in enumerate(payloads):
                request_id = f"{self.name}:{doc_entry.doc_index:06d}:{sample_index:03d}:{request_index:03d}"
                requests.append(ScoringRequest(request_id=request_id, payload=payload))
                metadata[request_id] = _ScoringRequestMeta(
                    doc_index=doc_entry.doc_index, sample_index=sample_index, request_index=request_index
                )

    def build_evaluation_requests(
        self,
        dataset: BenchmarkDataset,
        image_dir: str,
        scorer: BaseScorer | None,
    ) -> BenchmarkEvaluationRequests:
        doc_entries: list[_DocEntry] = dataset.metadata["doc_entries"]
        use_default_requests = getattr(scorer, "is_reward_scorer", False)
        # A reward model scores every document. A judge leaves out those the benchmark only generates: they get no
        # request and are outside the coverage, whether or not their images exist.
        not_judged = frozenset(
            doc_entry.doc_index for doc_entry in doc_entries if not doc_entry.judged and not use_default_requests
        )

        doc_payloads: dict[int, dict[str, Any]] = {}
        requests: list[ScoringRequest] = []
        request_meta: dict[str, _ScoringRequestMeta] = {}
        missing_images = 0

        for doc_entry in doc_entries:
            image_paths_by_sample, missing_for_doc = self._resolve_doc_generated_paths(
                image_dir=image_dir,
                doc_entry=doc_entry,
            )
            missing_images += missing_for_doc

            expected_images = len(doc_entry.samples) * self.images_per_prompt
            resolved_images = sum(len(paths) for paths in image_paths_by_sample)
            if resolved_images != expected_images:
                logger.warning(
                    "Skipping benchmark=%s doc_index=%d because generated images are incomplete "
                    "(resolved=%d expected=%d)",
                    self.name,
                    doc_entry.doc_index,
                    resolved_images,
                    expected_images,
                )
                continue

            eval_image_paths_by_sample = self._select_eval_image_paths_by_sample(image_paths_by_sample)

            doc_payloads[doc_entry.doc_index] = {
                "doc": doc_entry.doc,
                "image_paths": [path for paths in eval_image_paths_by_sample for path in paths],
                "image_paths_by_sample": [list(paths) for paths in eval_image_paths_by_sample],
                "sample_ids": [item_sample_id(sample) for sample in doc_entry.samples],
                "subset": doc_entry.subset,
            }

            if scorer is None or doc_entry.doc_index in not_judged:
                continue

            doc_requests, doc_request_meta = self._build_doc_scoring_requests(
                doc_entry=doc_entry,
                image_paths_by_sample=eval_image_paths_by_sample,
                image_dir=image_dir,
                use_default_requests=use_default_requests,
            )
            requests.extend(doc_requests)
            request_meta.update(doc_request_meta)

        if doc_entries and not doc_payloads:
            # Scoring nothing would report 0 and exit 0, which reads like a model that failed every prompt.
            raise RuntimeError(
                f"None of the {len(doc_entries)} docs of {self.name} has its generated images in {image_dir} "
                f"({missing_images} images missing). Generate them first, or check that output_dir, model_name and "
                "model_path match the generation run."
            )
        return BenchmarkEvaluationRequests(
            requests=requests,
            request_metadata={
                "doc_payloads": doc_payloads,
                "request_meta": request_meta,
                "image_dir": image_dir,
                "not_judged_docs": not_judged,
            },
            num_expected_samples=len(doc_entries),
            num_missing_images=missing_images,
        )

    def _eval_instances(
        self,
        doc_payloads: dict[int, dict[str, Any]],
        request_meta: dict[str, _ScoringRequestMeta],
        responses: list[ScoringResponse],
    ) -> dict[int, list[_EvalSampleInstance]]:
        """Each doc's samples in order, with their image paths, holding each sample's responses."""
        instances_by_doc = {
            doc_index: [_EvalSampleInstance(list(paths)) for paths in doc_payloads[doc_index]["image_paths_by_sample"]]
            for doc_index in sorted(doc_payloads)
        }
        for response in responses:
            meta = request_meta.get(response.request_id)
            if meta is not None:
                instances_by_doc[meta.doc_index][meta.sample_index].resps.append((meta.request_index, response))
        return instances_by_doc

    @staticmethod
    def _response_values(sample_instances: list[_EvalSampleInstance]) -> list[Any]:
        """What ``process_results`` receives: text, a reward score, or text with logprobs, in request order."""
        values: list[Any] = []
        for instance in sample_instances:
            for _, response in sorted(instance.resps, key=lambda item: item[0]):
                if response.logprobs is not None:
                    values.append({"text": str(response.text or ""), "logprobs": response.logprobs})
                elif response.score is not None:
                    values.append(float(response.score))
                else:
                    values.append(str(response.text))
        return values

    def _process_doc_results(
        self,
        doc_index: int,
        payload: dict[str, Any],
        sample_instances: list[_EvalSampleInstance],
        image_dir: str,
        is_reward_mode: bool,
    ) -> Any:
        doc = payload["doc"]
        if is_reward_mode:
            # None marks a sample whose scoring failed (the reward evaluator reports it with an error, no score).
            scores = [
                None if response.score is None else float(response.score)
                for instance in sample_instances
                for _, response in sorted(instance.resps, key=lambda item: item[0])
            ]
            with self._dataset_images_attached(doc) as attached_doc:
                return reward_process_results(results=scores, doc=attached_doc, group_by=self.spec.reward_group_by)
        results = self._response_values(sample_instances)
        if self.spec.process_results is None:
            raise RuntimeError(
                f"Benchmark '{self.name}' has no process_results hook but received non-numeric "
                f"(MLLM) results for doc_index={doc_index}. Define process_results in utils.py "
                "or use a reward-model evaluator."
            )

        image_paths_by_sample = [list(instance.image_paths) for instance in sample_instances]
        # How many times each reply's request has been sent, in the order of results (parse-retry rounds add up).
        num_attempts = [
            response.attempts
            for instance in sample_instances
            for _, response in sorted(instance.resps, key=lambda item: item[0])
        ]
        image_paths = [path for sample_paths in image_paths_by_sample for path in sample_paths]
        try:
            with self._dataset_images_attached(doc) as attached_doc:
                return _invoke_user_callable(
                    self.spec.process_results,
                    args=(attached_doc,),
                    kwargs={
                        "benchmark_args": dict(self.benchmark_args),
                        "context": self._context(image_dir=image_dir),
                        "results": results,
                        "image_paths": image_paths,
                        "image_paths_by_sample": image_paths_by_sample,
                        "num_attempts": num_attempts,
                    },
                )
        except Exception as exc:
            location = _callable_location(self.spec.process_results)
            sample_id = payload["sample_ids"][0]
            subset = payload["subset"]
            raise _HookExecutionError(
                (
                    f"Benchmark hook failed: process_results callable={location} doc_index={doc_index} "
                    f"sample_id={sample_id} subset={subset} num_results={len(results)}"
                ),
                debug_payload={
                    "hook": "process_results",
                    "hook_location": location,
                    "benchmark": self.name,
                    "doc_index": doc_index,
                    "sample_id": sample_id,
                    "subset": subset,
                    "num_sample_instances": len(sample_instances),
                    "num_result_items": len(results),
                    "image_paths": image_paths,
                    "image_paths_by_sample": image_paths_by_sample,
                    "results_preview": _preview_payload(results[:3]),
                },
            ) from exc

    def _reject_non_finite(self, result: Any, doc_index: int) -> None:
        """Drop docs whose results contain NaN or infinity; they corrupt averages and cannot be written as JSON."""
        found = first_non_finite(result)
        if found is None:
            return
        where, value = found
        location = _callable_location(self.spec.process_results) if self.spec.process_results else "process_results"
        raise _HookExecutionError(
            f"Benchmark hook returned a non-finite value: process_results callable={location} doc_index={doc_index}",
            debug_payload={"hook": "process_results", "hook_location": location, "benchmark": self.name,
                           "doc_index": doc_index, "non_finite": where or "result"},
        ) from ValueError(f"{where or 'the result'} is {value}; scores must be finite numbers (None for no score)")

    def _process_results_for_docs(
        self,
        doc_payloads: dict[int, dict[str, Any]],
        eval_instances_by_doc: dict[int, list[_EvalSampleInstance]],
        image_dir: str,
        is_reward_mode: bool,
    ) -> tuple[dict[int, Any], list[dict[str, Any]], list[_HookExecutionError]]:
        """Each doc's ``process_results``, by doc index; a doc whose hook raises is left out (its row records the
        error)."""
        raw_results: dict[int, Any] = {}
        rows: list[dict[str, Any]] = []
        failures: list[_HookExecutionError] = []
        for doc_index in sorted(doc_payloads):
            payload = doc_payloads[doc_index]
            sample_instances = eval_instances_by_doc[doc_index]
            try:
                result = self._process_doc_results(doc_index, payload, sample_instances, image_dir, is_reward_mode)
                self._reject_non_finite(result, doc_index)
            except _HookExecutionError as exc:
                # A malformed reply can invalidate one doc without invalidating the others.
                failures.append(exc)
                cause = exc.__cause__ or exc
                replies = [
                    value.get("text") if isinstance(value, dict) else value
                    for value in self._response_values(sample_instances)
                ]
                rows.append(
                    {
                        "doc_id": doc_index,
                        "process_results_error": f"{type(cause).__name__}: {cause}",
                        "evaluation": replies,
                    }
                )
                continue
            raw_results[doc_index] = result
            rows.append({"doc_id": doc_index, **(result if isinstance(result, dict) else {"result": result})})
        return raw_results, rows, failures

    def _aggregate(
        self,
        raw_results: list[Any],
        request_bundle: BenchmarkEvaluationRequests,
        scorer: BaseScorer | None,
        image_dir: str,
        is_reward_mode: bool,
    ) -> dict[str, Any]:
        if is_reward_mode:
            summary_payload: Any = reward_aggregate_results(
                raw_results, group_by=self.spec.reward_group_by, overall_by=self.spec.reward_overall_by
            )
        elif self.spec.aggregate_results is None:
            raise RuntimeError(
                f"Benchmark '{self.name}' has no aggregate_results hook but received non-numeric "
                "(MLLM) results. Define aggregate_results in utils.py or use a reward-model evaluator."
            )
        else:
            location = _callable_location(self.spec.aggregate_results)
            try:
                summary_payload = _invoke_user_callable(
                    self.spec.aggregate_results,
                    args=(raw_results,),
                    kwargs={
                        "benchmark_args": dict(self.benchmark_args),
                        "context": {
                            **self._context(image_dir=image_dir),
                            "num_expected_docs": request_bundle.num_expected_samples,
                            "num_evaluated_docs": len(raw_results),
                            "num_missing_images": request_bundle.num_missing_images,
                            "judge_used": bool(scorer is not None),
                        },
                    },
                )
            except Exception as exc:
                raise _HookExecutionError(
                    f"Benchmark hook failed: aggregate_results callable={location} num_raw_results={len(raw_results)}",
                    debug_payload={
                        "hook": "aggregate_results",
                        "hook_location": location,
                        "benchmark": self.name,
                        "num_raw_results": len(raw_results),
                        "num_missing_images": request_bundle.num_missing_images,
                        "results_preview": _preview_payload(raw_results[:3]),
                    },
                ) from exc
            if not isinstance(summary_payload, dict) and not _is_numeric(summary_payload):
                # A forgotten `return`, for example: a made-up overall_score would read like a model that scored it.
                returned = type(summary_payload).__name__
                raise _HookExecutionError(
                    f"Benchmark hook returned no summary: aggregate_results callable={location} returned {returned}",
                    debug_payload={
                        "hook": "aggregate_results",
                        "hook_location": location,
                        "benchmark": self.name,
                        "returned": _preview_payload(summary_payload),
                    },
                ) from TypeError(
                    f"aggregate_results returned {returned}; it must return the summary as a mapping with "
                    '"overall_score" (a bare number is taken as the overall score)'
                )

        if isinstance(summary_payload, dict):
            summary = dict(summary_payload)
        else:
            summary = {"overall_score": float(summary_payload)}
        summary.setdefault("benchmark", self.name)
        summary.setdefault("num_expected_samples", request_bundle.num_expected_samples)
        summary.setdefault("num_evaluated", len(raw_results))
        summary.setdefault("num_missing_images", request_bundle.num_missing_images)
        return summary

    @staticmethod
    def _request_metadata(
        request_bundle: BenchmarkEvaluationRequests,
    ) -> tuple[dict[int, dict[str, Any]], dict[str, _ScoringRequestMeta], str]:
        """What build_evaluation_requests recorded: each doc's payload, each request's place, the image directory."""
        metadata = request_bundle.request_metadata
        return metadata["doc_payloads"], metadata["request_meta"], metadata["image_dir"]

    def build_evaluation_artifacts(
        self,
        dataset: BenchmarkDataset,
        request_bundle: BenchmarkEvaluationRequests,
        responses: list[ScoringResponse],
        scorer: BaseScorer | None,
    ) -> BenchmarkEvaluationArtifacts:
        doc_payloads, request_meta, image_dir = self._request_metadata(request_bundle)
        eval_instances_by_doc = self._eval_instances(
            doc_payloads, request_meta, responses if scorer is not None else []
        )
        is_reward_mode = getattr(scorer, "is_reward_scorer", False) or (
            bool(responses) and all(response.score is not None for response in responses)
        )
        if is_reward_mode:
            _check_reward_failures(responses)
        raw_results, rows, failures = self._process_results_for_docs(
            doc_payloads=doc_payloads,
            eval_instances_by_doc=eval_instances_by_doc,
            image_dir=image_dir,
            is_reward_mode=is_reward_mode,
        )
        if failures:
            _report_process_results_failures(failures, num_docs=len(rows))
        summary = self._aggregate(list(raw_results.values()), request_bundle, scorer, image_dir, is_reward_mode)
        # What the scores rest on: the share of the documents that were to be scored that got a score. Without one
        # are the documents with a missing image, those whose process_results raised, and those it returned without
        # a score. The documents the benchmark only generates were not to be scored: they are counted on their own.
        not_judged = request_bundle.request_metadata["not_judged_docs"]
        num_to_score = request_bundle.num_expected_samples - len(not_judged)
        num_scored = sum(is_scored(result) for doc, result in raw_results.items() if doc not in not_judged)
        summary["coverage"] = num_scored / num_to_score if num_to_score else None
        if not_judged:
            summary["num_not_judged"] = len(not_judged)
        if failures:
            summary["num_process_results_failed"] = len(failures)
        return BenchmarkEvaluationArtifacts(summary=summary, jsonl_outputs={"results.jsonl": rows})

    def identify_retryable_requests(
        self,
        prepared: PreparedBenchmarkEvaluation,
        responses: list[ScoringResponse],
    ) -> list[str]:
        """Return request IDs to retry for a doc with failed or unparseable replies.

        If ``retry_request_indices`` is present, resend only those positions; an empty list exhausts retries.
        Otherwise resend all requests for the doc.
        """
        doc_payloads, request_meta, image_dir = self._request_metadata(prepared.request_bundle)
        # Reward-mode has no parse failures to retry.
        if not doc_payloads or not request_meta or (responses and all(r.score is not None for r in responses)):
            return []

        eval_instances_by_doc = self._eval_instances(doc_payloads, request_meta, responses)
        _, rows, _ = self._process_results_for_docs(
            doc_payloads=doc_payloads,
            eval_instances_by_doc=eval_instances_by_doc,
            image_dir=image_dir,
            is_reward_mode=False,
        )
        failed_request_ids = {response.request_id for response in responses if response.error is not None}
        retry_ids: list[str] = []
        for row in rows:
            # The doc's requests in the order process_results got their replies (sample, then request).
            ordered_ids = [
                response.request_id
                for instance in eval_instances_by_doc[row["doc_id"]]
                for _, response in sorted(instance.resps, key=lambda item: item[0])
            ]
            failed = any(request_id in failed_request_ids for request_id in ordered_ids)
            indices = row.get("retry_request_indices")
            if "process_results_error" not in row and isinstance(indices, list):
                chosen = {ordered_ids[i] for i in indices if isinstance(i, int) and 0 <= i < len(ordered_ids)}
                retry_ids.extend(request_id for request_id in ordered_ids if request_id in chosen)
            elif row.get("num_parse_failed", 0) > 0 or "process_results_error" in row or failed:
                retry_ids.extend(ordered_ids)
        return retry_ids
