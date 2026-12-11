"""GLM-Image (Z.ai / GLM-4.5V image branch) generation model."""

from __future__ import annotations

from typing import Any

import torch
from diffusers.pipelines.glm_image.pipeline_glm_image import GlmImagePipeline
from PIL import Image
from transformers import GlmImageProcessor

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


@register_image_model("glm_image")
class GlmImageModel(BaseImageModel):
    """Diffusers GLM-Image model adapter."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        device: str = "auto",
        dtype: str = "auto",
        device_map: Any | None = None,
        use_fast_processor: bool = False,
        pipeline_load_kwargs: dict[str, Any] | None = None,
        model_cpu_offload: bool = False,
        sequential_cpu_offload: bool = False,
        attention_slicing: bool = False,
        vae_slicing: bool = False,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 50,
        guidance_scale: float = 1.5,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        load_kwargs, device_map = load_pipeline_kwargs(
            self, device=device, dtype=dtype, default_dtype=torch.bfloat16, device_map=device_map,
            pipeline_load_kwargs=pipeline_load_kwargs,
        )
        processor_use_fast = bool(load_kwargs.pop("use_fast", use_fast_processor))
        # Transformers 5.5+ image processors use backend instead of use_fast.
        load_kwargs.setdefault(
            "processor",
            GlmImageProcessor.from_pretrained(
                model_path, subfolder="processor", backend="torchvision" if processor_use_fast else "pil"
            ),
        )

        self.pipeline = GlmImagePipeline.from_pretrained(model_path, **load_kwargs)
        self._pipeline_call_params = call_parameters(self.pipeline)

        place_pipeline(
            self.pipeline, self.device, device_map=device_map, model_cpu_offload=model_cpu_offload,
            sequential_cpu_offload=sequential_cpu_offload, attention_slicing=attention_slicing, vae_slicing=vae_slicing,
        )

        self.width = width
        self.height = height
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.diffusers_kwargs = dict(diffusers_kwargs or {})
        warn_unused_settings(self, type(self.pipeline).__name__, self._pipeline_call_params, {
            "width": width, "height": height, "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
        })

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

            base_kwargs: dict[str, Any] = {
                "prompt": [r.prompt for r in requests],
                "image": source_images,
                "height": self.height,
                "width": self.width,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
            }
        else:
            base_kwargs = {
                "prompt": [r.prompt for r in requests],
                "width": self.width,
                "height": self.height,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
            }

        call_kwargs = pipeline_call_kwargs(
            self._pipeline_call_params, base_kwargs, self.diffusers_kwargs, requests=requests, device=self.device
        )

        response = self.pipeline(**call_kwargs)
        return output_images(response, requests)
