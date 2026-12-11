"""Any diffusers pipeline as a model, configured in YAML only; plus the built-in models that need nothing else.

    generation:
      model_name: my_model                # names the run bundle
      model_path: org/model-on-the-hub
      adapter: diffusers
      pipeline_class: SanaPipeline        # a diffusers class name, or "module.path:Class" for a custom pipeline
      dtype: bfloat16
      width: 1024
      num_inference_steps: 20

Unsupported generation settings are ignored; ``diffusers_kwargs`` pass through. Edits run individually because
multi-reference pipelines treat an image list as references for one prompt. Set ``edit_only: true`` for pipelines
that require a source image.
"""

from __future__ import annotations

import importlib
from typing import Any

from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, load_rgb_image
from img_eval.inference.registry import register_image_model
from img_eval.models._diffusers import (
    call_parameters,
    load_pipeline_kwargs,
    output_images,
    pipeline_call_kwargs,
    place_pipeline,
    warn_unused_settings,
)


def _pipeline_class(name: str) -> Any:
    if ":" in name:
        module_name, _, attr = name.partition(":")
        return getattr(importlib.import_module(module_name), attr)
    import diffusers

    try:
        return getattr(diffusers, name)
    except AttributeError as exc:
        raise ValueError(f"diffusers has no pipeline class {name!r} (pipeline_class)") from exc


@register_image_model("diffusers")
class DiffusersPipelineModel(BaseImageModel):
    """A diffusers ``DiffusionPipeline`` subclass loaded with ``from_pretrained``."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        pipeline_class: str = "DiffusionPipeline",
        edit_only: bool = False,
        device: str = "auto",
        dtype: str = "auto",
        default_dtype: str = "bfloat16",
        device_map: Any | None = None,
        pipeline_load_kwargs: dict[str, Any] | None = None,
        model_cpu_offload: bool = False,
        sequential_cpu_offload: bool = False,
        attention_slicing: bool = False,
        vae_slicing: bool = False,
        width: int | None = None,
        height: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        true_cfg_scale: float | None = None,
        negative_prompt: str | None = None,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)
        load_kwargs, device_map = load_pipeline_kwargs(
            self, device=device, dtype=dtype, default_dtype=self._DTYPE_MAP[default_dtype], device_map=device_map,
            pipeline_load_kwargs=pipeline_load_kwargs,
        )
        self.pipeline_class = pipeline_class
        self.edit_only = bool(edit_only)
        self.pipeline = _pipeline_class(pipeline_class).from_pretrained(model_path, **load_kwargs)
        self._pipeline_call_params = call_parameters(self.pipeline)
        place_pipeline(
            self.pipeline, self.device, device_map=device_map, model_cpu_offload=model_cpu_offload,
            sequential_cpu_offload=sequential_cpu_offload, attention_slicing=attention_slicing, vae_slicing=vae_slicing,
        )

        self.width = width
        self.height = height
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.true_cfg_scale = true_cfg_scale
        self.negative_prompt = negative_prompt
        self.diffusers_kwargs = dict(diffusers_kwargs or {})
        warn_unused_settings(self, type(self.pipeline).__name__, self._pipeline_call_params, self._settings())

    def _settings(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "true_cfg_scale": self.true_cfg_scale,
            "negative_prompt": self.negative_prompt,
        }

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        settings = self._settings()
        params = self._pipeline_call_params
        edits = sum(1 for r in requests if r.conditioning_images)
        if self.edit_only and edits < len(requests):
            raise ValueError(
                f"{self.model_name} ({self.pipeline_class}) is edit-only: every request needs an input image"
            )
        if not edits:
            call_kwargs = pipeline_call_kwargs(
                params, {"prompt": [r.prompt for r in requests], **settings}, self.diffusers_kwargs,
                requests=requests, device=self.device,
            )
            return output_images(self.pipeline(**call_kwargs), requests)

        if "image" not in params:
            raise ValueError(
                f"{self.model_name} ({self.pipeline_class}) does not support image editing: "
                "the pipeline takes no input image"
            )
        missing = [r.prompt_id or r.idx for r in requests if r.primary_conditioning_image is None]
        if missing:
            raise ValueError(f"Edit batch has requests without a conditioning image: {missing}")
        images: list[Image.Image] = []
        for r in requests:
            source = load_rgb_image(r.primary_conditioning_image)
            call_kwargs = pipeline_call_kwargs(
                params, {"prompt": [r.prompt], "image": [source], **settings}, self.diffusers_kwargs,
                requests=[r], device=self.device,
            )
            images.extend(output_images(self.pipeline(**call_kwargs), [r]))
        return images


def _preset(
    kwargs: dict[str, Any], pipeline_class: str, default_dtype: str, **call_defaults: Any
) -> DiffusersPipelineModel:
    """The generic model with a model's pipeline class and dtype; YAML can still override both."""
    kwargs.setdefault("pipeline_class", pipeline_class)
    kwargs.setdefault("default_dtype", default_dtype)
    defaults = {key: value for key, value in call_defaults.items() if value is not None}
    if defaults:
        kwargs["diffusers_kwargs"] = {**defaults, **(kwargs.get("diffusers_kwargs") or {})}
    return DiffusersPipelineModel(**kwargs)


@register_image_model("auraflow")
def auraflow(**kwargs: Any) -> DiffusersPipelineModel:
    return _preset(kwargs, "AuraFlowPipeline", "bfloat16")


@register_image_model("kolors")
def kolors(**kwargs: Any) -> DiffusersPipelineModel:
    return _preset(kwargs, "KolorsPipeline", "float16")


@register_image_model("krea")
def krea(**kwargs: Any) -> DiffusersPipelineModel:
    """Krea 2 Raw and Turbo (text-to-image)."""
    return _preset(kwargs, "Krea2Pipeline", "bfloat16")


@register_image_model("ernie_image")
def ernie_image(use_pe: bool = True, **kwargs: Any) -> DiffusersPipelineModel:
    """Baidu ERNIE-Image and ERNIE-Image-Turbo; ``use_pe`` toggles the prompt enhancer."""
    return _preset(kwargs, "ErnieImagePipeline", "bfloat16", use_pe=bool(use_pe))


@register_image_model("firered_image_edit")
def firered_image_edit(**kwargs: Any) -> DiffusersPipelineModel:
    """FireRed-Image-Edit 1.1 (built on Qwen-Image-Edit-Plus; edit-only)."""
    kwargs.setdefault("edit_only", True)
    return _preset(kwargs, "QwenImageEditPlusPipeline", "bfloat16")


@register_image_model("pixart")
def pixart(model_path: str, **kwargs: Any) -> DiffusersPipelineModel:
    """PixArt-α, or PixArt-Σ when the path says ``sigma``."""
    pipeline_class = "PixArtSigmaPipeline" if "sigma" in model_path.lower() else "PixArtAlphaPipeline"
    return _preset({**kwargs, "model_path": model_path}, pipeline_class, "float16")


@register_image_model("sana")
def sana(model_path: str, **kwargs: Any) -> DiffusersPipelineModel:
    """Sana, or Sana-Sprint when the path says ``sprint``."""
    pipeline_class = "SanaSprintPipeline" if "sprint" in model_path.lower() else "SanaPipeline"
    return _preset({**kwargs, "model_path": model_path}, pipeline_class, "float16")


@register_image_model("cogview")
def cogview(model_path: str, guidance_scale: float | None = None, **kwargs: Any) -> DiffusersPipelineModel:
    """CogView4, or CogView3-Plus when the path says ``cogview3`` (guidance 7.0 by default, per its README)."""
    cogview3 = "cogview3" in model_path.lower()
    if guidance_scale is None and cogview3:
        guidance_scale = 7.0
    return _preset(
        {**kwargs, "model_path": model_path, "guidance_scale": guidance_scale},
        "CogView3PlusPipeline" if cogview3 else "CogView4Pipeline",
        "bfloat16",
    )


@register_image_model("lumina_2")
def lumina_2(
    model_path: str, cfg_trunc_ratio: float = 0.25, cfg_normalization: bool = True, **kwargs: Any
) -> DiffusersPipelineModel:
    """Lumina-Image-2.0 (CFG truncation and normalization), or Lumina-Next for other paths."""
    path = model_path.lower()
    kwargs["model_path"] = model_path
    if "lumina-image-2" in path or "lumina-2" in path or "lumina_2" in path:
        return _preset(
            kwargs, "Lumina2Pipeline", "float16", cfg_trunc_ratio=cfg_trunc_ratio, cfg_normalization=cfg_normalization
        )
    return _preset(kwargs, "LuminaPipeline", "float16")
