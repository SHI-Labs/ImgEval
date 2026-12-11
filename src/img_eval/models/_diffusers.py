"""Shared loading, sampling, and image helpers for diffusers adapters."""

from __future__ import annotations

import inspect
import logging
import math
import os
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, load_rgb_image

logger = logging.getLogger(__name__)


def load_pipeline_kwargs(
    adapter: BaseImageModel,
    *,
    device: str,
    dtype: str,
    default_dtype: Any,
    device_map: Any | None,
    pipeline_load_kwargs: dict[str, Any] | None,
) -> tuple[dict[str, Any], Any | None]:
    """``from_pretrained`` kwargs and the effective ``device_map``; sets ``adapter.device``.

    Under Accelerate (several processes) each process loads the pipeline onto its own GPU (``device_map="cuda"``).
    """
    accelerator = adapter._setup_distributed(device)
    if accelerator.num_processes > 1:
        device_map = "cuda"
    load_kwargs = dict(pipeline_load_kwargs or {})
    load_kwargs["dtype"] = adapter._DTYPE_MAP.get(dtype, default_dtype)
    if device_map is not None:
        load_kwargs["device_map"] = device_map
    return load_kwargs, device_map


def cached_snapshot_when_offline(model_path: str, load_kwargs: Mapping[str, Any] | None = None) -> str:
    """The directory of ``model_path``'s cached snapshot when the Hub is offline (``HF_HUB_OFFLINE=1``), else
    ``model_path`` as it is.

    Given a repository id, diffusers asks the Hub for the repository's revision before it loads custom pipeline code
    or sharded weights, whether or not the files are cached, and fails offline. Given a directory it asks nothing.
    ``load_kwargs`` are the ``from_pretrained`` kwargs, read for ``revision`` and ``cache_dir``.
    """
    from huggingface_hub import constants, hf_hub_download

    if not constants.HF_HUB_OFFLINE or os.path.isdir(model_path):
        return model_path
    load_kwargs = load_kwargs or {}
    # The snapshot is where its model_index.json is, as diffusers finds it offline. A pipeline download caches only
    # the files it needs, so the snapshot need not hold the whole repository.
    return os.path.dirname(
        hf_hub_download(
            model_path, "model_index.json", revision=load_kwargs.get("revision"),
            cache_dir=load_kwargs.get("cache_dir"), local_files_only=True,
        )
    )


def place_pipeline(
    pipeline: Any,
    device: Any,
    *,
    device_map: Any | None,
    model_cpu_offload: bool = False,
    sequential_cpu_offload: bool = False,
    attention_slicing: bool = False,
    vae_slicing: bool = False,
) -> None:
    """Offload the pipeline, or move it to ``device`` unless ``device_map`` already placed it; silence its bars."""
    # Offloading needs the device too: without one, diffusers offloads every rank of a multi-GPU run to cuda:0.
    if model_cpu_offload:
        pipeline.enable_model_cpu_offload(device=device)
    elif sequential_cpu_offload:
        pipeline.enable_sequential_cpu_offload(device=device)
    elif device_map is None:
        pipeline.to(device)
    if attention_slicing:
        pipeline.enable_attention_slicing()
    if vae_slicing:
        pipeline.enable_vae_slicing()
    pipeline.set_progress_bar_config(disable=True)


def edit_pipeline(pipeline_cls: Any, pipeline: Any, dtype: Any) -> Any:
    """A ``pipeline_cls`` (an image-to-image pipeline) over the components of ``pipeline``, bars silenced.

    ``dtype`` is the dtype ``pipeline`` was loaded with. ``from_pipe`` casts the shared components to the dtype it is
    given and to float32 when given none: the model would then run in float32 for both pipelines, with twice the
    memory and a multiple of the time.
    """
    edit = pipeline_cls.from_pipe(pipeline, dtype=dtype)
    edit.set_progress_bar_config(disable=True)
    return edit


def call_parameters(pipeline: Any) -> set[str]:
    return set(inspect.signature(pipeline.__call__).parameters)


def warn_unused_settings(
    adapter: BaseImageModel, pipeline_name: str, accepted: Collection[str], settings: dict[str, Any]
) -> None:
    """Log one WARNING that names the settings the launch file sets and the pipeline's call does not take.

    Such a setting never reaches the pipeline (the call-kwargs filter drops it), while the run manifest records it.
    ``settings`` are the call settings as the adapter's constructor received them and ``accepted`` the argument names
    the pipeline's call takes. A value that is ``None`` or the constructor's own default did not come from the launch
    file and is not reported.
    """
    defaults = inspect.signature(type(adapter).__init__).parameters
    unused = sorted(
        name
        for name, value in settings.items()
        if value is not None
        and name not in accepted
        and not (name in defaults and value == defaults[name].default)
    )
    if unused:
        logger.warning(
            "%s: %s takes no %s; the launch file sets %s without effect",
            adapter.model_name, pipeline_name, ", ".join(unused), "it" if len(unused) == 1 else "them",
        )


def request_generators(requests: Sequence[Instance], device: Any) -> list[Any] | None:
    """One generator per request, seeded with its ``seed``: each image then depends on its own seed only, not on the
    requests that share its pipeline call (batch size, multi-GPU sharding, resuming). ``None`` if a request has none."""
    if not requests or any(request.seed is None for request in requests):
        return None
    import torch

    return [torch.Generator(device=device).manual_seed(int(request.seed or 0)) for request in requests]


def pipeline_call_kwargs(
    pipeline_call_params: set[str],
    settings: dict[str, Any],
    diffusers_kwargs: dict[str, Any],
    *,
    requests: Sequence[Instance] = (),
    device: Any = "cpu",
) -> dict[str, Any]:
    """The settings that are set and that the pipeline accepts, then ``diffusers_kwargs``; one image per prompt, and
    one seeded generator per request in ``requests`` (unless ``diffusers_kwargs`` sets a generator)."""
    call_kwargs = {key: value for key, value in settings.items() if value is not None and key in pipeline_call_params}
    call_kwargs.update(diffusers_kwargs)
    if "num_images_per_prompt" in pipeline_call_params:
        call_kwargs["num_images_per_prompt"] = 1
    return add_request_generators(call_kwargs, pipeline_call_params, requests, device)


def add_request_generators(
    call_kwargs: dict[str, Any], pipeline_call_params: set[str], requests: Sequence[Instance], device: Any
) -> dict[str, Any]:
    """Adds ``request_generators`` as ``generator`` if the pipeline takes one and the call does not set it already."""
    if "generator" in pipeline_call_params and "generator" not in call_kwargs:
        generators = request_generators(requests, device)
        if generators is not None:
            call_kwargs["generator"] = generators
    return call_kwargs


def output_images(output: Any, requests: Sequence[Instance]) -> list[Image.Image]:
    images = list(output.images)
    if len(images) != len(requests):
        raise RuntimeError(f"Pipeline returned {len(images)} images for {len(requests)} requests")
    return images


def edit_sources(requests: Sequence[Instance], max_pixels: int, multiple: int) -> list[Image.Image]:
    """Load edit sources, cap their area at ``max_pixels``, and align each side to ``multiple``.

    Large source images can exhaust GPU memory when edited at their original resolution.
    """
    sources = []
    for request in requests:
        if request.primary_conditioning_image is None:
            missing = request.prompt_id or request.idx
            raise ValueError(f"Edit request missing conditioning image for prompt_id={missing}")
        image = load_rgb_image(request.primary_conditioning_image)
        scale = min(1.0, math.sqrt(max_pixels / (image.width * image.height)))
        size = (max(multiple, int(image.width * scale) // multiple * multiple),
                max(multiple, int(image.height * scale) // multiple * multiple))
        sources.append(image if size == image.size else image.resize(size, Image.Resampling.LANCZOS))
    return sources


def same_size_batches(images: Sequence[Image.Image]) -> list[list[int]]:
    """Group image positions by size; diffusers resizes mixed-size batches to the first image."""
    groups: dict[tuple[int, int], list[int]] = {}
    for index, image in enumerate(images):
        groups.setdefault(image.size, []).append(index)
    return list(groups.values())
