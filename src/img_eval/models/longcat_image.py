"""LongCat Image generation and editing model."""

from __future__ import annotations

from typing import Any

import torch
from diffusers.pipelines.longcat_image.pipeline_longcat_image import LongCatImagePipeline
from diffusers.pipelines.longcat_image.pipeline_longcat_image_edit import LongCatImageEditPipeline
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, load_rgb_image
from img_eval.inference.registry import register_image_model
from img_eval.models._diffusers import (
    add_request_generators,
    call_parameters,
    load_pipeline_kwargs,
    place_pipeline,
    warn_unused_settings,
)


def _is_edit_model(model_path: str) -> bool:
    return "edit" in model_path.lower()


@register_image_model("longcat_image")
class LongCatImageModel(BaseImageModel):
    """Diffusers LongCat Image adapter (T2I or editing, one request per call)."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        device: str = "auto",
        dtype: str = "auto",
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
        negative_prompt: str | None = None,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        self._is_edit = _is_edit_model(model_path)

        load_kwargs, device_map = load_pipeline_kwargs(
            self, device=device, dtype=dtype, default_dtype=torch.bfloat16, device_map=device_map,
            pipeline_load_kwargs=pipeline_load_kwargs,
        )

        pipeline_cls = LongCatImageEditPipeline if self._is_edit else LongCatImagePipeline
        self.pipeline = pipeline_cls.from_pretrained(model_path, **load_kwargs)
        self._pipeline_call_params = call_parameters(self.pipeline)

        place_pipeline(
            self.pipeline, self.device, device_map=device_map, model_cpu_offload=model_cpu_offload,
            sequential_cpu_offload=sequential_cpu_offload, attention_slicing=attention_slicing, vae_slicing=vae_slicing,
        )

        self.width = width
        self.height = height
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.negative_prompt = negative_prompt
        self.diffusers_kwargs = dict(diffusers_kwargs or {})
        # The T2I and the edit pipeline take different extras, so diffusers_kwargs is filtered like the settings.
        warn_unused_settings(self, type(self.pipeline).__name__, self._pipeline_call_params, {
            "width": width, "height": height, "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale, "negative_prompt": negative_prompt, **self.diffusers_kwargs,
        })

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if len(requests) != 1:
            raise ValueError(f"longcat_image only supports batch_size=1, got {len(requests)} requests")

        request = requests[0]
        has_conditioning = bool(request.conditioning_images)

        if has_conditioning and not self._is_edit:
            raise ValueError(
                "longcat_image T2I model does not support image editing; "
                "use an edit model_path (e.g. meituan-longcat/LongCat-Image-Edit)"
            )
        if not has_conditioning and self._is_edit:
            raise ValueError(
                "longcat_image edit model requires a conditioning image for editing; "
                "use a T2I model_path (e.g. meituan-longcat/LongCat-Image) for text-to-image"
            )

        if has_conditioning:
            source = request.primary_conditioning_image
            if source is None:
                raise ValueError(
                    f"Edit request missing conditioning image for prompt_id={request.prompt_id or request.idx}"
                )
            call_kwargs: dict[str, Any] = {
                k: v
                for k, v in {
                    "image": load_rgb_image(source),
                    "prompt": request.prompt,
                    "num_inference_steps": self.num_inference_steps,
                    "guidance_scale": self.guidance_scale,
                    "negative_prompt": self.negative_prompt,
                }.items()
                if v is not None and k in self._pipeline_call_params
            }
        else:
            call_kwargs = {
                k: v
                for k, v in {
                    "prompt": request.prompt,
                    "width": self.width,
                    "height": self.height,
                    "num_inference_steps": self.num_inference_steps,
                    "guidance_scale": self.guidance_scale,
                    "negative_prompt": self.negative_prompt,
                }.items()
                if v is not None and k in self._pipeline_call_params
            }

        call_kwargs.update({k: v for k, v in self.diffusers_kwargs.items() if k in self._pipeline_call_params})
        if "num_images_per_prompt" in self._pipeline_call_params:
            call_kwargs["num_images_per_prompt"] = 1

        add_request_generators(call_kwargs, self._pipeline_call_params, [request], self.device)
        images = list(self.pipeline(**call_kwargs).images)
        if len(images) != 1:
            raise RuntimeError(f"Pipeline returned {len(images)} images for 1 prompt")
        return images
