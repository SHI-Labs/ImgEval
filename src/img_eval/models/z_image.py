"""Z-Image generation model."""

from __future__ import annotations

from typing import Any

import torch
from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline
from diffusers.pipelines.z_image.pipeline_z_image_img2img import ZImageImg2ImgPipeline
from peft import PeftModel
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model
from img_eval.models._diffusers import (
    call_parameters,
    edit_pipeline,
    edit_sources,
    load_pipeline_kwargs,
    output_images,
    pipeline_call_kwargs,
    place_pipeline,
    same_size_batches,
    warn_unused_settings,
)


@register_image_model("z_image")
class ZImageModel(BaseImageModel):
    """Diffusers Z-Image model adapter."""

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
        cfg_normalization: bool | None = None,
        cfg_truncation: float | None = None,
        lora_path: str | None = None,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        load_kwargs, device_map = load_pipeline_kwargs(
            self, device=device, dtype=dtype, default_dtype=torch.float16, device_map=device_map,
            pipeline_load_kwargs=pipeline_load_kwargs,
        )

        self._dtype = load_kwargs["dtype"]
        self.pipeline = ZImagePipeline.from_pretrained(model_path, **load_kwargs)
        if lora_path is not None:
            self.pipeline.transformer = PeftModel.from_pretrained(
                self.pipeline.transformer,
                lora_path,
                torch_dtype=load_kwargs["dtype"],
            )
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
        self.cfg_normalization = cfg_normalization
        self.cfg_truncation = cfg_truncation
        self.diffusers_kwargs = dict(diffusers_kwargs or {})
        warn_unused_settings(self, type(self.pipeline).__name__, self._pipeline_call_params, {
            "width": width, "height": height, "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale, "negative_prompt": negative_prompt,
            "cfg_normalization": cfg_normalization, "cfg_truncation": cfg_truncation,
        })

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []

        is_edit = any(r.conditioning_images for r in requests)
        # Z-Image pipelines assert one negative prompt per prompt instead of repeating a single string.
        negative_prompt = None if self.negative_prompt is None else [self.negative_prompt] * len(requests)

        if is_edit:
            if not hasattr(self, "_edit_pipeline"):
                self._edit_pipeline = edit_pipeline(ZImageImg2ImgPipeline, self.pipeline, self._dtype)
                self._edit_pipeline_call_params = call_parameters(self._edit_pipeline)

            # Img2img edits at the source's size, which must be a multiple of 16, up to the T2I area; the pipeline
            # resizes a batch to its first image's size, so each size is one call.
            area = (self.width or 1024) * (self.height or 1024)
            sources = edit_sources(requests, area, multiple=16)
            images: list[Image.Image] = [None] * len(requests)  # type: ignore[list-item]
            for indices in same_size_batches(sources):
                batch = [requests[index] for index in indices]
                width, height = sources[indices[0]].size
                base = {
                    "prompt": [r.prompt for r in batch],
                    "image": [sources[index] for index in indices],
                    "width": width,
                    "height": height,
                    "num_inference_steps": self.num_inference_steps,
                    "guidance_scale": self.guidance_scale,
                    "negative_prompt": None if negative_prompt is None else negative_prompt[: len(batch)],
                    "cfg_normalization": self.cfg_normalization,
                    "cfg_truncation": self.cfg_truncation,
                }
                call_kwargs = pipeline_call_kwargs(
                    self._edit_pipeline_call_params, base, self.diffusers_kwargs, requests=batch, device=self.device
                )
                for index, image in zip(indices, output_images(self._edit_pipeline(**call_kwargs), batch)):
                    images[index] = image
            return images

        pipeline, params = self.pipeline, self._pipeline_call_params
        base = {
            "prompt": [r.prompt for r in requests],
            "width": self.width,
            "height": self.height,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "negative_prompt": negative_prompt,
            "cfg_normalization": self.cfg_normalization,
            "cfg_truncation": self.cfg_truncation,
        }

        call_kwargs = pipeline_call_kwargs(params, base, self.diffusers_kwargs, requests=requests, device=self.device)

        return output_images(pipeline(**call_kwargs), requests)
