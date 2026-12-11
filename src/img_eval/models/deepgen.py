"""DeepGen image generation model."""

from __future__ import annotations

import functools
import inspect
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from typing import Any

import torch
from diffusers import DiffusionPipeline
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, load_rgb_image
from img_eval.inference.registry import register_image_model
from img_eval.models._diffusers import add_request_generators, cached_snapshot_when_offline, warn_unused_settings

logger = logging.getLogger(__name__)


def _suppress_deepgen_runtime_noise() -> None:
    for name in (
        "diffusers.pipelines.pipeline_utils",
        "transformers.modeling_utils",
        "transformers.utils.loading_report",
        "transformers.integrations.tensor_parallel",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)


@contextmanager
def _silence_third_party_output() -> Iterator[None]:
    with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink), redirect_stderr(sink):
        yield


def _apply_runtime_compat(pipeline: Any, vlm_model_path: str | None, attn_implementation: str | None) -> None:
    """Load extras and patch get_rope_index for transformers compatibility."""
    load_extras = getattr(pipeline, "_load_extras", None)
    extras_loaded = bool(getattr(pipeline, "_extras_loaded", False))
    if callable(load_extras) and not extras_loaded:
        load_kwargs: dict[str, Any] = {}
        if vlm_model_path is not None:
            load_kwargs["vlm_model_path"] = vlm_model_path
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation
        with _silence_third_party_output():
            load_extras(**load_kwargs)

    lmm = getattr(pipeline, "lmm", None)
    if lmm is None:
        return

    if not hasattr(lmm, "language_model"):
        language_model = getattr(lmm, "model", None)
        if language_model is not None:
            setattr(lmm, "language_model", language_model)

    if not hasattr(lmm, "visual"):
        inner_model = getattr(lmm, "model", None)
        visual = getattr(inner_model, "visual", None) if inner_model is not None else None
        if visual is not None:
            # Transformers 5 returns BaseModelOutputWithPooling; the pipeline expects a tensor.
            def _visual_compat(pixel_values: Any, **kwargs: Any) -> Any:
                out = visual(pixel_values, **kwargs)
                return out.pooler_output if hasattr(out, "pooler_output") else out

            setattr(lmm, "visual", _visual_compat)

    model = getattr(lmm, "model", None)
    if model is None:
        model = getattr(lmm, "language_model", None)
    get_rope_index = getattr(model, "get_rope_index", None)
    if get_rope_index is None or not callable(get_rope_index):
        return

    signature = inspect.signature(get_rope_index)
    if "mm_token_type_ids" not in signature.parameters:
        return

    sentinel = "_img_eval_mm_token_type_ids_compat"
    if bool(getattr(model, sentinel, False)):
        return

    @functools.wraps(get_rope_index)
    def _wrapped_get_rope_index(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("mm_token_type_ids") is None:
            input_ids = kwargs.get("input_ids")
            if input_ids is None and args:
                input_ids = args[0]
            if torch.is_tensor(input_ids):
                mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
                image_token_id = getattr(pipeline, "image_token_id", None)
                if image_token_id is not None:
                    mm_token_type_ids = mm_token_type_ids.masked_fill(input_ids == int(image_token_id), 1)
                kwargs["mm_token_type_ids"] = mm_token_type_ids
        return get_rope_index(*args, **kwargs)

    setattr(model, "get_rope_index", _wrapped_get_rope_index)
    setattr(model, sentinel, True)


def _warn_without_flash_attention(pipeline: Any, attn_implementation: str | None) -> None:
    """The pipeline loads its language model with flash_attention_2 and, when that fails, with sdpa, without a word."""
    requested = attn_implementation or "flash_attention_2"  # the pipeline's default
    config = getattr(getattr(pipeline, "lmm", None), "config", None)
    in_use = getattr(config, "_attn_implementation", None)
    if requested != "flash_attention_2" or in_use in (None, requested):
        return
    try:
        import flash_attn  # noqa: F401

        reason = "it did not load"
    except Exception:
        reason = "flash-attn cannot be imported"
    logger.warning(
        "deepgen: the language model runs attn_implementation=%s, not flash_attention_2 (%s): the images differ from "
        "those drawn with flash-attn",
        in_use, reason,
    )


@register_image_model("deepgen")
class DeepGenModel(BaseImageModel):
    """Diffusers DeepGen model adapter."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        device: str = "auto",
        dtype: str = "auto",
        device_map: Any | None = None,
        trust_remote_code: bool = False,
        vlm_model_path: str | None = None,
        attn_implementation: str | None = None,
        pipeline_load_kwargs: dict[str, Any] | None = None,
        model_cpu_offload: bool = False,
        width: int = 512,
        height: int = 512,
        num_inference_steps: int = 50,
        guidance_scale: float = 4.0,
        negative_prompt: str = "",
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        accelerator = self._setup_distributed(device)
        if accelerator.num_processes > 1:
            device_map = "cuda"

        load_kwargs = dict(pipeline_load_kwargs or {})
        load_kwargs["dtype"] = self._DTYPE_MAP.get(dtype, torch.bfloat16)
        if vlm_model_path is not None:
            load_kwargs["vlm_model_path"] = vlm_model_path
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation
        if device_map is not None:
            load_kwargs["device_map"] = device_map

        from img_eval.models._transformers5_compat import install_all as _install_compat
        _install_compat()

        _suppress_deepgen_runtime_noise()
        if trust_remote_code:
            logger.warning("trust_remote_code=True for deepgen (model_path=%s)", model_path)
        with _silence_third_party_output():
            # The repository's pipeline code: by repository id, diffusers needs the Hub to load it.
            self.pipeline = DiffusionPipeline.from_pretrained(
                cached_snapshot_when_offline(model_path, load_kwargs), trust_remote_code=trust_remote_code,
                **load_kwargs,
            )
        self._pipeline_call_params = set(inspect.signature(self.pipeline.__call__).parameters)

        if model_cpu_offload:
            enable_offload = getattr(self.pipeline, "enable_model_cpu_offload", None)
            if callable(enable_offload):
                enable_offload(device=self.device)
            elif device_map is None:
                self.pipeline.to(self.device)
        elif device_map is None:
            self.pipeline.to(self.device)
        self.pipeline.set_progress_bar_config(disable=True)

        self.width = width
        self.height = height
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.negative_prompt = negative_prompt
        self.diffusers_kwargs = dict(diffusers_kwargs or {})
        warn_unused_settings(self, type(self.pipeline).__name__, self._pipeline_call_params, {
            "width": width, "height": height, "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale, "negative_prompt": negative_prompt,
        })

        _apply_runtime_compat(self.pipeline, vlm_model_path, attn_implementation)
        _warn_without_flash_attention(self.pipeline, attn_implementation)

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []

        is_edit = any(r.conditioning_images for r in requests)

        if is_edit:
            source_images = []
            for r in requests:
                if r.primary_conditioning_image is None:
                    raise ValueError(f"Edit request missing conditioning image for prompt_id={r.prompt_id or r.idx}")
                source_images.append(load_rgb_image(r.primary_conditioning_image))

            base: dict[str, Any] = {
                "prompt": [r.prompt for r in requests],
                "image": source_images,
                "negative_prompt": self.negative_prompt,
                "height": self.height,
                "width": self.width,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
            }
        else:
            base = {
                "prompt": [r.prompt for r in requests],
                "negative_prompt": self.negative_prompt,
                "height": self.height,
                "width": self.width,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
            }

        call_kwargs = {k: v for k, v in base.items() if v is not None and k in self._pipeline_call_params}
        call_kwargs.update(self.diffusers_kwargs)
        if "num_images_per_prompt" in self._pipeline_call_params:
            call_kwargs["num_images_per_prompt"] = 1

        add_request_generators(call_kwargs, self._pipeline_call_params, requests, self.device)
        with _silence_third_party_output():
            images = list(self.pipeline(**call_kwargs).images)
        if len(images) != len(requests):
            raise RuntimeError(f"Pipeline returned {len(images)} images for {len(requests)} requests")
        return images
