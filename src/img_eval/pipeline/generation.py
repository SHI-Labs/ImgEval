"""Generation phase: build each benchmark's plan and generate the pending images with one shared model."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from PIL import Image

from img_eval.benchmarks.base import (
    BaseImageBenchmark,
    GenerationItem,
    item_conditioning_images,
    item_metadata,
    item_prompt,
    item_request_type,
    item_sample_id,
    item_subset,
)
from img_eval.cli_paths import generation_dir, log_file, refusals_file
from img_eval.config import RunConfig
from img_eval.inference.base import BaseImageModel, Instance, Refusal
from img_eval.pipeline.runtime import (
    Factories,
    Shared,
    check_run_bundle_model,
    cleanup_cuda_memory,
    prepare_benchmark,
)
from img_eval.runtime_types import ConditioningImage, DatasetImageRef, GeneratedImageRef
from img_eval.utils.distributed import (
    configure_cuda_device,
    disable_cudnn_attention,
    shard_round_robin,
    single_process_context,
)
from img_eval.utils.errors import rank_context
from img_eval.utils.images import (
    BackgroundImageWriter,
    GenerationRecord,
    generated_image_candidates,
    generated_image_filename,
    recorded_generation,
    resolve_generated_image_path,
)
from img_eval.utils.io import ensure_dir
from img_eval.utils.logging import run_log
from img_eval.utils.run_manifest import (
    begin_generation_session,
    complete_generation,
    discard_evaluations,
    discard_evaluations_of_other_settings,
    generation_fingerprint,
    has_evaluation_results,
    load_refusals,
    record_refusal,
)

if TYPE_CHECKING:
    from img_eval.utils.distributed import DistributedContext
    from img_eval.utils.progress import ProgressReporter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationPrecheck:
    total_prompts: int
    total_images: int
    pending_images: int
    output_model_root: Path
    # The run's image file format (normalized).
    output_format: str
    generation_plan: Any
    # Names of reusable outputs: the existing files, without those of images that are generated again. None when
    # rewriting all outputs.
    existing_outputs: frozenset[str] | None
    # The digest of each sample's inputs (by sample_id), which its images record.
    input_digests: Callable[[str], str]
    # The fingerprint of the run's generation settings, which its images record.
    settings_fingerprint: str
    # Existing images a resumed run generates again: made from other inputs, or with other settings or another seed.
    num_other_inputs_images: int
    num_other_settings_images: int
    # Existing images it keeps although they record no settings (made with another tool, for example).
    num_unrecorded_images: int
    # With keep_refusals: the lines of gen/refusals.jsonl that stand (these images are not pending), and the number
    # of the plan's other refused images, which are requested again.
    kept_refusals: tuple[Mapping[str, Any], ...] = ()
    num_other_refusals: int = 0

    @property
    def kept_refused_images(self) -> frozenset[tuple[str, int]]:
        """The kept refusals as (sample_id, sample_index)."""
        return frozenset(_refused_image(refusal) for refusal in self.kept_refusals)


def _refused_image(refusal: Mapping[str, Any]) -> tuple[str, int]:
    """(sample_id, sample_index) of a line of gen/refusals.jsonl, whose ``image`` is ``<sample_id>-<k>``."""
    sample_id, _, sample_index = str(refusal["image"]).rpartition("-")
    return sample_id, int(sample_index)


@dataclass(frozen=True)
class _SubsetGenerationWorkItem:
    """This rank's share of one subset: its pending requests, or (``dependency_aware``) the samples of its
    multi-turn chains, whose requests are built wave by wave."""

    samples: list[GenerationItem]
    pending_requests: list[Instance]
    pending_count: int
    dependency_aware: bool


def _shard_dependency_aware_samples_by_document(
    samples: list[GenerationItem],
    distributed: DistributedContext,
) -> list[GenerationItem]:
    """Shard multi-turn samples by document so each dependency chain stays on one rank."""
    if not distributed.enabled or distributed.world_size <= 1:
        return samples

    doc_groups: dict[int, list[GenerationItem]] = {}
    for sample in samples:
        doc_index = item_metadata(sample).get("doc_index", 0)
        doc_groups.setdefault(doc_index, []).append(sample)

    assigned: list[GenerationItem] = []
    for group_idx, doc_index in enumerate(sorted(doc_groups)):
        if group_idx % distributed.world_size == distributed.rank:
            assigned.extend(doc_groups[doc_index])
    return assigned


def _list_existing_outputs(output_model_root: Path) -> frozenset[str]:
    """List output filenames once for efficient resume checks."""
    with os.scandir(output_model_root) as entries:
        return frozenset(entry.name for entry in entries)


def _pixels_digest(image: Image.Image) -> str:
    digest = hashlib.sha256(f"{image.mode} {image.width}x{image.height} ".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def _dataset_image_digest(image: DatasetImageRef) -> str:
    stored = image.stored() if image.stored is not None else None
    if stored is None:
        return "pixels:" + _pixels_digest(image.load())
    return "file:" + hashlib.sha256(stored).hexdigest()


def _request_seed(seed: int, sample_index: int) -> int:
    """Image k of every prompt is generated with ``generation.seed + k``, and records that seed."""
    return seed + sample_index


class _InputDigests:
    """SHA-256 fingerprint of a sample's prompt, request type and conditioning inputs.

    Use stored file bytes for path images, pixels for hook-created images and the referenced turn's
    digest for dependent turns. Images record the fingerprint so changed inputs trigger regeneration.
    """

    def __init__(self, generation_plan: Any) -> None:
        self._samples = {
            item_sample_id(sample): sample
            for samples in generation_plan.subset_to_samples.values()
            for sample in samples
        }
        self._digests: dict[str, str] = {}
        self._dataset_images: dict[DatasetImageRef, str] = {}

    def __call__(self, sample_id: str) -> str:
        digest = self._digests.get(sample_id)
        if digest is None:
            sample = self._samples[sample_id]
            inputs = {
                "request_type": item_request_type(sample),
                "prompt": item_prompt(sample),
                "images": [[image.role, self._image(image.image)] for image in item_conditioning_images(sample)],
            }
            digest = self._digests[sample_id] = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        return digest

    def prefetch(self, sample_ids: Iterable[str]) -> None:
        """Hash dataset images and referenced turns on worker threads."""
        todo, seen = list(sample_ids), set()
        images: dict[DatasetImageRef, None] = {}
        while todo:
            sample_id = todo.pop()
            if sample_id in seen or sample_id not in self._samples:
                continue
            seen.add(sample_id)
            for conditioning in item_conditioning_images(self._samples[sample_id]):
                if isinstance(conditioning.image, DatasetImageRef) and conditioning.image not in self._dataset_images:
                    images[conditioning.image] = None
                elif isinstance(conditioning.image, GeneratedImageRef):
                    todo.append(conditioning.image.sample_id)
        if images:
            workers = min(8, os.cpu_count() or 1)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="img_eval-digest") as pool:
                self._dataset_images.update(zip(images, pool.map(_dataset_image_digest, images)))

    def _image(self, image: Any) -> str:
        if isinstance(image, GeneratedImageRef):
            return "turn:" + (self(image.sample_id) if image.sample_id in self._samples else image.sample_id)
        if isinstance(image, DatasetImageRef):
            if image not in self._dataset_images:
                self._dataset_images[image] = _dataset_image_digest(image)
            return self._dataset_images[image]
        if isinstance(image, Image.Image):
            return "pixels:" + _pixels_digest(image)
        try:
            return "file:" + hashlib.sha256(Path(image).read_bytes()).hexdigest()
        except (OSError, TypeError, ValueError):
            return "path:" + str(image)


@dataclass(frozen=True)
class _ExistingOutputs:
    """What a resumed run does with the existing images of its plan (image counts)."""

    # The files of the images that are generated again.
    stale: frozenset[str] = frozenset()
    other_inputs: int = 0
    other_settings: int = 0
    # Images kept without recorded settings.
    unrecorded: int = 0


def _check_existing_outputs(
    cfg: RunConfig,
    generation_plan: Any,
    output_model_root: Path,
    output_format: str,
    existing_outputs: frozenset[str],
    input_digests: _InputDigests,
    settings_fingerprint: str,
) -> _ExistingOutputs:
    """Compare what each existing image records (inputs digest, settings fingerprint, seed) with this run.

    An image that records settings is reused only if settings, seed and inputs are this run's. One that records no
    settings is kept and counted: overwrite_existing: false must not destroy files it cannot identify, such as
    images made with another tool and put here to be scored. If it records its inputs, those are still checked.

    An image can have files in several formats. The first one decides, since that is the file evaluation scores;
    if it is not reused, none of the image's files is, and the image is generated again in the run's format.
    """
    stale: set[str] = set()
    counts: Counter[str] = Counter()
    # Images whose recorded inputs are still to be compared: (sample_id, the image's existing files, the recorded
    # inputs digest, whether the image records settings).
    to_check: list[tuple[str, list[str], str, bool]] = []
    for samples in generation_plan.subset_to_samples.values():
        for sample in samples:
            sample_id = item_sample_id(sample)
            for sample_index in range(cfg.images_per_prompt):
                candidates = generated_image_candidates(output_model_root, sample_id, sample_index, output_format)
                names = [path.name for path in candidates if path.name in existing_outputs]
                if not names:
                    continue
                record = recorded_generation(output_model_root / names[0])
                if record is None:
                    counts["unrecorded"] += 1
                elif record.settings is None:
                    to_check.append((sample_id, names, record.inputs, False))
                elif record.settings != settings_fingerprint or record.seed != _request_seed(cfg.seed, sample_index):
                    counts["other_settings"] += 1
                    stale.update(names)
                else:
                    to_check.append((sample_id, names, record.inputs, True))
    # Input digests read the dataset's images: compute them only for the images that passed the cheaper checks.
    input_digests.prefetch(sample_id for sample_id, _, _, _ in to_check)
    for sample_id, names, inputs, records_settings in to_check:
        if inputs != input_digests(sample_id):
            counts["other_inputs"] += 1
            stale.update(names)
        elif not records_settings:
            counts["unrecorded"] += 1
    return _ExistingOutputs(
        stale=frozenset(stale),
        other_inputs=counts["other_inputs"],
        other_settings=counts["other_settings"],
        unrecorded=counts["unrecorded"],
    )


def _count_pending_images(
    cfg: RunConfig,
    generation_plan: Any,
    output_model_root: Path,
    output_format: str,
    existing_outputs: frozenset[str],
) -> int:
    """Count the images of the plan that have no reusable output."""
    pending = 0
    for samples in generation_plan.subset_to_samples.values():
        for sample in samples:
            for sample_index in range(cfg.images_per_prompt):
                existing = _resolve_existing_sample_output_path(
                    output_model_root=output_model_root,
                    sample=sample,
                    sample_index=sample_index,
                    output_format=output_format,
                    existing_outputs=existing_outputs,
                )
                if existing is None:
                    pending += 1
    return pending


def _recorded_refusals(
    cfg: RunConfig,
    generation_plan: Any,
    output_model_root: Path,
    output_format: str,
    existing_outputs: frozenset[str],
    input_digests: _InputDigests,
    settings_fingerprint: str,
) -> tuple[list[Mapping[str, Any]], int]:
    """The refusals of earlier sessions that ``keep_refusals`` lets stand, and how many others the plan has.

    A refusal stands under the rule that keeps an image: it was recorded for this very request (inputs) with this
    run's settings and seed. The provider is not asked again for such an image. Any other recorded refusal (other
    settings, other inputs, or a line that records neither) is of another request, so its image is requested.
    """
    recorded = {str(refusal.get("image")): refusal for refusal in load_refusals(cfg)}
    kept: list[Mapping[str, Any]] = []
    others = 0
    for samples in generation_plan.subset_to_samples.values():
        for sample in samples:
            sample_id = item_sample_id(sample)
            for sample_index in range(cfg.images_per_prompt):
                refusal = recorded.get(f"{sample_id}-{sample_index}")
                if refusal is None or _resolve_existing_sample_output_path(
                    output_model_root, sample, sample_index, output_format, existing_outputs
                ):
                    continue  # never refused, or the image exists by now
                this_run = GenerationRecord(
                    inputs=input_digests(sample_id),
                    settings=settings_fingerprint,
                    seed=_request_seed(cfg.seed, sample_index),
                )
                if all(refusal.get(key) == value for key, value in dataclasses.asdict(this_run).items()):
                    kept.append(refusal)
                else:
                    others += 1
    return kept, others


def prepare_generation_precheck(cfg: RunConfig, benchmark: BaseImageBenchmark) -> GenerationPrecheck:
    """Build generation plan and count pending images before model startup."""
    output_model_root = ensure_dir(generation_dir(cfg))
    generation_plan = benchmark.build_generation_plan()
    total_prompts = sum(len(samples) for samples in generation_plan.subset_to_samples.values())
    total_images = total_prompts * cfg.images_per_prompt
    input_digests = _InputDigests(generation_plan)
    output_format = cfg.output_format
    settings_fingerprint = generation_fingerprint(cfg)
    existing_outputs = None if cfg.overwrite_existing else _list_existing_outputs(output_model_root)
    checked = _ExistingOutputs()
    if existing_outputs:
        checked = _check_existing_outputs(
            cfg,
            generation_plan,
            output_model_root,
            output_format,
            existing_outputs,
            input_digests,
            settings_fingerprint,
        )
        existing_outputs = existing_outputs - checked.stale
    pending_images = (
        total_images
        if existing_outputs is None
        else _count_pending_images(cfg, generation_plan, output_model_root, output_format, existing_outputs)
    )
    kept_refusals: list[Mapping[str, Any]] = []
    num_other_refusals = 0
    if cfg.keep_refusals and existing_outputs is not None:
        kept_refusals, num_other_refusals = _recorded_refusals(
            cfg,
            generation_plan,
            output_model_root,
            output_format,
            existing_outputs,
            input_digests,
            settings_fingerprint,
        )
        pending_images -= len(kept_refusals)
    return GenerationPrecheck(
        total_prompts=total_prompts,
        total_images=total_images,
        pending_images=pending_images,
        output_model_root=output_model_root,
        output_format=output_format,
        generation_plan=generation_plan,
        existing_outputs=existing_outputs,
        input_digests=input_digests,
        settings_fingerprint=settings_fingerprint,
        num_other_inputs_images=checked.other_inputs,
        num_other_settings_images=checked.other_settings,
        num_unrecorded_images=checked.unrecorded,
        kept_refusals=tuple(kept_refusals),
        num_other_refusals=num_other_refusals,
    )


def log_reused_images(precheck: GenerationPrecheck) -> None:
    """Report the existing images a resumed run generates again, those it keeps without being able to check them,
    and the refusals it keeps: one line per reason, with the number of images."""
    if precheck.kept_refusals:
        logger.info(
            "[GENERATION] %d images that the model's provider refused in an earlier run are not requested again "
            "(keep_refusals: true); refusals.jsonl keeps them",
            len(precheck.kept_refusals),
        )
    if precheck.num_other_refusals:
        logger.info(
            "[GENERATION] %d images that the model's provider refused in an earlier run are requested again: the "
            "refusals were recorded for other settings or inputs than this run's, or do not record them",
            precheck.num_other_refusals,
        )
    if precheck.num_other_settings_images:
        logger.warning(
            "[GENERATION] %d existing images in %s were generated with other settings than this run's (model_path, "
            "adapter, an adapter setting, seed or output_format changed since); generating them again",
            precheck.num_other_settings_images,
            precheck.output_model_root,
        )
    if precheck.num_unrecorded_images:
        logger.warning(
            "[GENERATION] %d existing images in %s are kept, but they do not record the settings they were generated "
            "with (images made with another tool, for example), so nothing shows that they match this run's "
            "settings. overwrite_existing: true generates them again",
            precheck.num_unrecorded_images,
            precheck.output_model_root,
        )
    if precheck.num_other_inputs_images:
        logger.warning(
            "[GENERATION] %d existing images in %s were generated from other inputs than the benchmark gives now (its "
            "dataset or generation plan changed since); generating them again",
            precheck.num_other_inputs_images,
            precheck.output_model_root,
        )


def _load_dataset_images(requests: list[Instance]) -> list[Instance]:
    """Decode the dataset images of one batch; plans and pending requests hold ``DatasetImageRef`` instead."""
    loaded: list[Instance] = []
    for request in requests:
        if any(isinstance(conditioning.image, DatasetImageRef) for conditioning in request.conditioning_images):
            request = dataclasses.replace(
                request,
                conditioning_images=tuple(
                    ConditioningImage(role=conditioning.role, image=conditioning.image.load())
                    if isinstance(conditioning.image, DatasetImageRef)
                    else conditioning
                    for conditioning in request.conditioning_images
                ),
            )
        loaded.append(request)
    return loaded


def _prefetch_dataset_images(batches: list[list[Instance]]) -> Iterator[tuple[list[Instance], list[Instance]]]:
    """Yield ``(batch, batch with dataset images decoded)``, decoding the next batch on a thread meanwhile."""
    if not batches:
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="img_eval-prefetch") as pool:
        upcoming = pool.submit(_load_dataset_images, batches[0])
        for position, batch in enumerate(batches):
            loaded = upcoming.result()
            if position + 1 < len(batches):
                upcoming = pool.submit(_load_dataset_images, batches[position + 1])
            yield batch, loaded


class _RefusedImages:
    """The images of this rank's share that the model's provider refused to make (``Refusal``).

    A refused image has no file: none is written, and one left by an earlier run is removed, since evaluation would
    score it as this run's. Each is recorded in ``gen/refusals.jsonl`` with the provider's reason and with what its
    image would have recorded. The refusals kept from earlier runs (``keep_refusals``) count from the start.
    """

    def __init__(self, cfg: RunConfig, precheck: GenerationPrecheck) -> None:
        self._cfg = cfg
        self._precheck = precheck
        self.images: set[tuple[str, int]] = set(precheck.kept_refused_images)

    def add(self, sample_id: str, sample_index: int, reason: str) -> None:
        precheck = self._precheck
        for path in generated_image_candidates(
            precheck.output_model_root, sample_id, sample_index, precheck.output_format
        ):
            path.unlink(missing_ok=True)
        record = GenerationRecord(
            inputs=precheck.input_digests(sample_id),
            settings=precheck.settings_fingerprint,
            seed=_request_seed(self._cfg.seed, sample_index),
        )
        record_refusal(self._cfg, image=f"{sample_id}-{sample_index}", reason=reason, record=record)
        self.images.add((sample_id, sample_index))
        logger.info("[GENERATION] No image for %s-%d: %s", sample_id, sample_index, reason)


def _persist_generated_output(
    writer: BackgroundImageWriter, output: Image.Image, request: Instance, record: GenerationRecord
) -> None:
    if not isinstance(output, Image.Image):
        raise TypeError(
            f"Unsupported generation output type for prompt_id={request.prompt_id}: "
            f"{type(output).__name__}. Expected PIL.Image.Image."
        )
    writer.submit(output, request.save_path, record)


def _resolve_existing_sample_output_path(
    output_model_root: Path,
    sample: GenerationItem,
    sample_index: int,
    output_format: str,
    existing_outputs: frozenset[str] | None = None,
) -> Path | None:
    """First existing output for this sample: from the listing taken at stage start, else from the file system."""
    if existing_outputs is None:
        return resolve_generated_image_path(
            directory=output_model_root,
            prompt_id=item_sample_id(sample),
            sample_index=sample_index,
            preferred_output_format=output_format,
        )
    for path in generated_image_candidates(
        directory=output_model_root,
        prompt_id=item_sample_id(sample),
        sample_index=sample_index,
        preferred_output_format=output_format,
    ):
        if path.name in existing_outputs:
            return path
    return None


def _conditioning_dependency_sample_ids(sample: GenerationItem) -> tuple[str, ...]:
    dependency_ids: list[str] = []
    for conditioning in item_conditioning_images(sample):
        payload = conditioning.image
        if isinstance(payload, GeneratedImageRef):
            dependency_ids.append(payload.sample_id)
    return tuple(dependency_ids)


def _resolve_conditioning_images_for_sample(
    sample: GenerationItem,
    sample_lookup: dict[str, GenerationItem],
    output_model_root: Path,
    sample_index: int,
    output_format: str,
) -> tuple[ConditioningImage, ...]:
    resolved: list[ConditioningImage] = []
    for conditioning in item_conditioning_images(sample):
        payload = conditioning.image
        if not isinstance(payload, GeneratedImageRef):
            resolved.append(conditioning)
            continue

        dependency_sample = sample_lookup.get(payload.sample_id)
        if dependency_sample is None:
            raise RuntimeError(f"Sample '{item_sample_id(sample)}' depends on unknown sample_id='{payload.sample_id}'")

        dependency_path = _resolve_existing_sample_output_path(
            output_model_root=output_model_root,
            sample=dependency_sample,
            sample_index=sample_index,
            output_format=output_format,
        )
        if dependency_path is None:
            raise RuntimeError(
                f"Dependency output missing for sample '{item_sample_id(sample)}' dependency='{payload.sample_id}' "
                f"sample_index={sample_index}"
            )

        resolved.append(ConditioningImage(role=conditioning.role, image=str(dependency_path)))
    return tuple(resolved)


def _instance_from_benchmark_sample(
    sample: GenerationItem,
    output_model_root: Path,
    output_format: str,
    sample_index: int,
    request_idx: int,
    benchmark: str,
    seed: int,
    sample_lookup: dict[str, GenerationItem] | None = None,
) -> Instance:
    conditioning_images = item_conditioning_images(sample)
    if sample_lookup is not None:
        conditioning_images = _resolve_conditioning_images_for_sample(
            sample=sample,
            sample_lookup=sample_lookup,
            output_model_root=output_model_root,
            sample_index=sample_index,
            output_format=output_format,
        )

    save_path = output_model_root / generated_image_filename(
        prompt_id=item_sample_id(sample), sample_index=sample_index, output_format=output_format
    )
    return Instance.from_generation(
        prompt=item_prompt(sample),
        save_path=str(save_path),
        prompt_id=item_sample_id(sample),
        sample_index=sample_index,
        subset=item_subset(sample),
        idx=request_idx,
        benchmark=benchmark,
        request_type=cast(Any, item_request_type(sample)),
        conditioning_images=conditioning_images,
        metadata=dict(item_metadata(sample)),
        seed=_request_seed(seed, sample_index),
    )


def _run_dependency_aware_subset_generation(
    model: BaseImageModel,
    samples: list[GenerationItem],
    output_model_root: Path,
    output_format: str,
    benchmark: str,
    seed: int,
    sample_index: int,
    generation_batch_size: int,
    existing_outputs: frozenset[str] | None,
    progress: Any | None,
    writer: BackgroundImageWriter,
    record: Callable[[Instance], GenerationRecord],
    refused: _RefusedImages,
) -> None:
    """Generate multi-turn chains in waves: a turn runs once every turn it reads has been written.

    A turn that reads a refused turn's image is not requested and counts as refused too.
    """
    sample_lookup = {item_sample_id(sample): sample for sample in samples}
    # Nothing is left to do for a turn whose image exists, or whose refusal is kept from an earlier run.
    completed_sample_ids = {
        item_sample_id(sample)
        for sample in samples
        if (item_sample_id(sample), sample_index) in refused.images
        or existing_outputs is not None
        and _resolve_existing_sample_output_path(
            output_model_root=output_model_root,
            sample=sample,
            sample_index=sample_index,
            output_format=output_format,
            existing_outputs=existing_outputs,
        )
    }
    generated_count = 0
    while len(completed_sample_ids) < len(samples):
        ready_samples = [
            sample
            for sample in samples
            if item_sample_id(sample) not in completed_sample_ids
            and set(_conditioning_dependency_sample_ids(sample)) <= completed_sample_ids
        ]
        if not ready_samples:
            unresolved = [
                item_sample_id(sample) for sample in samples if item_sample_id(sample) not in completed_sample_ids
            ]
            raise RuntimeError(
                "Dependency-aware generation encountered unresolved or cyclic sample dependencies. "
                f"Remaining samples: {unresolved}"
            )
        for sample in list(ready_samples):
            missing = [
                dependency
                for dependency in _conditioning_dependency_sample_ids(sample)
                if (dependency, sample_index) in refused.images
            ]
            if missing:
                refused.add(
                    item_sample_id(sample), sample_index, f"not requested: its input image {missing[0]} was refused"
                )
                completed_sample_ids.add(item_sample_id(sample))
                ready_samples.remove(sample)
                if progress is not None:
                    progress.update(1)
        requests = [
            _instance_from_benchmark_sample(
                sample=sample,
                output_model_root=output_model_root,
                output_format=output_format,
                sample_index=sample_index,
                request_idx=generated_count + position,
                benchmark=benchmark,
                seed=seed,
                sample_lookup=sample_lookup,
            )
            for position, sample in enumerate(ready_samples)
        ]
        _generate_requests(model, requests, generation_batch_size, writer, progress, record, refused)
        completed_sample_ids.update(item_sample_id(sample) for sample in ready_samples)
        generated_count += len(ready_samples)
        # The next wave reads this wave's outputs as conditioning images.
        writer.flush()


def _work_items(
    cfg: RunConfig,
    precheck: GenerationPrecheck,
    distributed: DistributedContext,
) -> list[_SubsetGenerationWorkItem]:
    """This rank's share of each subset: the pending requests, or the documents of multi-turn chains."""
    output_model_root = precheck.output_model_root
    existing_outputs = precheck.existing_outputs
    output_format = precheck.output_format
    kept_refused = precheck.kept_refused_images
    work_items: list[_SubsetGenerationWorkItem] = []

    for subset, samples in precheck.generation_plan.subset_to_samples.items():
        if any(_conditioning_dependency_sample_ids(sample) for sample in samples):
            # A later turn reads an earlier turn's output, so each document's chain stays on one rank.
            source_samples = _shard_dependency_aware_samples_by_document(samples, distributed=distributed)
            if distributed.enabled and distributed.world_size > 1:
                logger.info(
                    "[GENERATION] Dependency-aware subset=%s: sharding %d samples by document "
                    "(rank=%d assigned %d samples)",
                    subset,
                    len(samples),
                    distributed.rank,
                    len(source_samples),
                )
            pending_count = sum(
                1
                for item in source_samples
                for sample_index in range(cfg.images_per_prompt)
                if (item_sample_id(item), sample_index) not in kept_refused
                and (
                    existing_outputs is None
                    or _resolve_existing_sample_output_path(
                        output_model_root=output_model_root,
                        sample=item,
                        sample_index=sample_index,
                        output_format=output_format,
                        existing_outputs=existing_outputs,
                    )
                    is None
                )
            )
            work_items.append(
                _SubsetGenerationWorkItem(
                    samples=list(source_samples),
                    pending_requests=[],
                    pending_count=pending_count,
                    dependency_aware=True,
                )
            )
            continue

        # Rewriting everything: shard the samples. Resuming: shard what is still missing, so ranks stay balanced.
        source_samples = shard_round_robin(samples, distributed) if cfg.overwrite_existing else samples
        pending_requests: list[Instance] = []
        for item in source_samples:
            for sample_index in range(cfg.images_per_prompt):
                if (item_sample_id(item), sample_index) in kept_refused:
                    continue
                if existing_outputs is not None and _resolve_existing_sample_output_path(
                    output_model_root=output_model_root,
                    sample=item,
                    sample_index=sample_index,
                    output_format=output_format,
                    existing_outputs=existing_outputs,
                ):
                    continue
                pending_requests.append(
                    _instance_from_benchmark_sample(
                        sample=item,
                        output_model_root=output_model_root,
                        output_format=output_format,
                        sample_index=sample_index,
                        request_idx=len(pending_requests),
                        benchmark=cfg.benchmark,
                        seed=cfg.seed,
                    )
                )
        if not cfg.overwrite_existing:
            pending_requests = shard_round_robin(pending_requests, distributed=distributed)
        work_items.append(
            _SubsetGenerationWorkItem(
                samples=[],
                pending_requests=pending_requests,
                pending_count=len(pending_requests),
                dependency_aware=False,
            )
        )
    return work_items


def _seed_global_random_state(requests: list[Instance]) -> None:
    """Seed Python, NumPy and torch from the batch's first seed.

    Adapters using global RNG repeat output when batching is unchanged; per-request generators
    remain batch-independent.
    """
    seed = requests[0].seed if requests else None
    if seed is None:
        return
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def _generate_requests(
    model: BaseImageModel,
    requests: list[Instance],
    batch_size: int,
    writer: BackgroundImageWriter,
    progress: Any | None,
    record: Callable[[Instance], GenerationRecord],
    refused: _RefusedImages,
) -> None:
    requests_by_type: dict[str, list[Instance]] = {}
    for request in requests:
        requests_by_type.setdefault(request.request_type, []).append(request)
    for typed_requests in requests_by_type.values():
        batches = [typed_requests[start : start + batch_size] for start in range(0, len(typed_requests), batch_size)]
        for request_batch, loaded_batch in _prefetch_dataset_images(batches):
            _seed_global_random_state(loaded_batch)
            outputs = model.generate(loaded_batch)
            if len(outputs) != len(request_batch):
                raise RuntimeError(f"Model returned {len(outputs)} outputs for {len(request_batch)} requests")
            if progress is not None:
                progress.update(len(request_batch))
            for request, output in zip(request_batch, outputs):
                if isinstance(output, Refusal):
                    refused.add(request.prompt_id, request.sample_index, output.reason)
                    continue
                _persist_generated_output(writer, output=output, request=request, record=record(request))


def _image_records(precheck: GenerationPrecheck) -> Callable[[Instance], GenerationRecord]:
    """What each image written for this plan records: the digest of its inputs, the settings fingerprint, its seed."""

    def record(request: Instance) -> GenerationRecord:
        return GenerationRecord(
            inputs=precheck.input_digests(request.prompt_id), settings=precheck.settings_fingerprint, seed=request.seed
        )

    return record


def _replaced_images_of_other_inputs(cfg: RunConfig, precheck: GenerationPrecheck) -> int:
    """How many existing images this session replaces that were made from other inputs than the benchmark gives now
    (another prompt or input image for the same file name: its data was edited, or documents moved).

    A resumed run has counted them. A run that rewrites every image did not look at the existing ones, and does
    here: it is asked only when results depend on the answer.
    """
    if not cfg.overwrite_existing:
        return precheck.num_other_inputs_images
    existing_outputs = _list_existing_outputs(precheck.output_model_root)
    if not existing_outputs:
        return 0
    return _check_existing_outputs(
        cfg,
        precheck.generation_plan,
        precheck.output_model_root,
        precheck.output_format,
        existing_outputs,
        cast(_InputDigests, precheck.input_digests),
        precheck.settings_fingerprint,
    ).other_inputs


def _discard_results_the_session_makes_untrue(cfg: RunConfig, precheck: GenerationPrecheck) -> None:
    """Remove, before the session writes, the evaluation results that would no longer describe ``gen/``.

    Results made from images of other generation settings go: the session leaves images of this run's settings.
    Results of these settings stay when the session draws again, or adds, images of the requests they were made
    from. They go, whichever evaluator gave them, when it replaces an image made from other inputs: each of them
    scored that image, and the one that takes its place is of another prompt.
    """
    removed = discard_evaluations_of_other_settings(cfg)
    if removed:
        logger.warning(
            "[GENERATION] Removed the results of earlier evaluations (%s): they scored images that were not made "
            "with this run's generation settings (other settings or seed, or none recorded), so they do not "
            "describe the images this run leaves in %s",
            ", ".join(f"{directory.name}/" for directory in removed),
            precheck.output_model_root,
        )
    if not has_evaluation_results(cfg):
        return
    other_inputs = _replaced_images_of_other_inputs(cfg, precheck)
    if other_inputs:
        removed = discard_evaluations(cfg)
        logger.warning(
            "[GENERATION] Removed the results of earlier evaluations (%s): this run replaces %d images that were "
            "made from other inputs than the benchmark gives now (its dataset or generation plan changed since), so "
            "they do not describe the images this run leaves in %s",
            ", ".join(f"{directory.name}/" for directory in removed),
            other_inputs,
            precheck.output_model_root,
        )


def _generate(
    cfg: RunConfig,
    model: BaseImageModel,
    precheck: GenerationPrecheck,
    distributed: DistributedContext,
    reporter: ProgressReporter,
) -> None:
    work_items = _work_items(cfg, precheck, distributed)
    if distributed.is_main_process:
        # Before any rank writes (they wait at the barrier below): from now until every image is written, gen/ can
        # hold images of this run's settings next to images of others, and its manifest says so. Results that
        # earlier evaluations made from the images it held, and that the session makes untrue, go first.
        _discard_results_the_session_makes_untrue(cfg, precheck)
        begin_generation_session(
            cfg,
            pending_images=precheck.pending_images,
            total_images=precheck.total_images,
            num_gpu=distributed.world_size if distributed.enabled else 1,
            unrecorded_images=precheck.num_unrecorded_images,
            kept_refusals=precheck.kept_refusals,
        )
    # All ranks must finish their existence checks before any rank writes, or the shards would disagree.
    if distributed.enabled and distributed.world_size > 1:
        distributed.barrier()

    if distributed.enabled and not distributed.is_main_process:
        progress_cm: Any = nullcontext(None)
    else:
        local_pending = sum(item.pending_count for item in work_items)
        total = local_pending if distributed.enabled else precheck.pending_images
        progress_cm = reporter.stage("generation", total=total, unit="image")

    batch_size = cfg.batch_size
    record = _image_records(precheck)
    refused = _RefusedImages(cfg, precheck)
    # Images are encoded and written on background threads while the model generates the next batch.
    writer = BackgroundImageWriter(max_pending=max(8, 2 * batch_size))
    with progress_cm as progress, writer:
        if progress is not None:
            progress.message("Generating images")
        for item in work_items:
            if not item.dependency_aware:
                _generate_requests(model, item.pending_requests, batch_size, writer, progress, record, refused)
                continue
            for sample_index in range(cfg.images_per_prompt):
                _run_dependency_aware_subset_generation(
                    model=model,
                    samples=item.samples,
                    output_model_root=precheck.output_model_root,
                    output_format=precheck.output_format,
                    benchmark=cfg.benchmark,
                    seed=cfg.seed,
                    sample_index=sample_index,
                    generation_batch_size=batch_size,
                    existing_outputs=precheck.existing_outputs,
                    progress=progress,
                    writer=writer,
                    record=record,
                    refused=refused,
                )
    if writer.black:
        logger.warning(
            "[GENERATION] %d of %d images written are entirely black (%s%s): what a model that computed NaN returns, "
            "or a safety checker that blocked the image. They are scored like the model's other images.",
            len(writer.black),
            writer.written,
            ", ".join(sorted(writer.black)[:5]),
            ", ..." if len(writer.black) > 5 else "",
        )


def _generation_summary(cfg: RunConfig, precheck: GenerationPrecheck) -> dict[str, Any]:
    return {
        "model_name": cfg.model_name,
        "model_path": cfg.model_path,
        "benchmark": cfg.benchmark,
        "subsets": {
            subset: {
                "num_prompts": len(samples),
                "num_images": len(samples) * cfg.images_per_prompt,
                "output_dir": str(precheck.output_model_root),
            }
            for subset, samples in precheck.generation_plan.subset_to_samples.items()
        },
    }


def log_generation_outcome(cfg: RunConfig, precheck: GenerationPrecheck) -> None:
    """The closing lines of a benchmark's generation: the images that do not exist because the model's provider
    refused them, and the number that do. For the process that knows the whole plan, once every image is dealt with."""
    # What the session recorded, with the refusals it kept; without a session, those it would have kept.
    refusals = load_refusals(cfg) if precheck.pending_images > 0 else list(precheck.kept_refusals)
    if refusals:
        logger.warning(
            "[GENERATION] %d of %d images were refused by the model's provider and do not exist (%s%s). %s lists "
            "them with the provider's reason. Evaluation treats them as missing images; running this config "
            "again with overwrite_existing: false %s.",
            len(refusals),
            precheck.total_images,
            ", ".join(str(refusal["image"]) for refusal in refusals[:5]),
            ", ..." if len(refusals) > 5 else "",
            refusals_file(cfg),
            "does not ask for them again (keep_refusals: true)"
            if cfg.keep_refusals
            else "asks for them again, unless keep_refusals: true takes these refusals as final",
        )
    logger.info("[GENERATION] DONE images=%d", precheck.total_images - len(refusals))


def _generate_run(
    cfg: RunConfig,
    model: Shared[BaseImageModel],
    distributed: DistributedContext,
    factories: Factories,
) -> dict[str, Any]:
    if distributed.is_main_process:
        logger.info("[GENERATION] START model=%s benchmark=%s", cfg.model_name, cfg.benchmark)
        logger.info("[GENERATION] Preparing dataset cache=%s", cfg.dataset_dir or "huggingface-default")
    try:
        check_run_bundle_model(cfg, record=distributed.is_main_process)
        benchmark = prepare_benchmark(cfg, factories, distributed)
        precheck = prepare_generation_precheck(cfg, benchmark)
        if distributed.is_main_process:
            logger.info(
                "[GENERATION] Plan ready: total_prompts=%d total_images=%d pending=%d",
                precheck.total_prompts,
                precheck.total_images,
                precheck.pending_images,
            )
            log_reused_images(precheck)
        if precheck.pending_images == 0:
            if distributed.is_main_process:
                logger.info(
                    "[GENERATION] %s; skipping model startup",
                    "No image is left to request" if precheck.kept_refusals else "All images already exist",
                )
        else:
            if not model.started and distributed.is_main_process:
                logger.info("[GENERATION] Loading model")
            _generate(cfg, model.get(cfg), precheck, distributed, factories.reporter(cfg, distributed))
    except Exception as exc:
        raise RuntimeError(
            f"Generation failed for {cfg.model_name} on {cfg.benchmark} [{rank_context()}]: {exc}"
        ) from exc

    # Every rank finishes writing before any rank moves on (or exits and is torn down by the launcher).
    if distributed.enabled:
        distributed.barrier()
    if distributed.is_main_process:
        complete_generation(
            cfg, generated=precheck.pending_images > 0, unrecorded_images=precheck.num_unrecorded_images
        )
        log_generation_outcome(cfg, precheck)
    return _generation_summary(cfg, precheck)


def run_generation(
    runs: Sequence[RunConfig],
    distributed: DistributedContext | None = None,
    factories: Factories | None = None,
    on_error: Callable[[RunConfig, BaseException], None] | None = None,
    on_done: Callable[[RunConfig], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Generate the pending images of each run (benchmark) with one model, loaded when first needed.

    Returns each benchmark's summary on the main process. The first failure is raised, unless ``on_error`` is given:
    then a failed benchmark is passed to it and the next one runs (single process only; distributed workers must
    fail together). ``on_done`` is called on the main process once every rank has written a benchmark's images.
    """
    context = distributed or single_process_context()
    factories = factories or Factories()
    configure_cuda_device(context)
    disable_cudnn_attention()
    summaries: dict[str, dict[str, Any]] = {}
    with Shared(factories.model, "model") as model:
        for cfg in runs:
            with run_log(log_file(cfg)):
                try:
                    summary = _generate_run(cfg, model, context, factories)
                except Exception as exc:
                    if on_error is None:
                        raise
                    on_error(cfg, exc)
                    continue
            if context.is_main_process:
                summaries[cfg.benchmark] = summary
                if on_done is not None:
                    on_done(cfg)
    cleanup_cuda_memory("generation stage")
    return summaries
