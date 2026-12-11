"""Stable Diffusion (SD3 and SDXL) model adapter."""

from __future__ import annotations

import inspect
from typing import Any

import torch
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import StableDiffusion3Pipeline
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3_img2img import StableDiffusion3Img2ImgPipeline
from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import StableDiffusionXLPipeline
from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_img2img import (
    StableDiffusionXLImg2ImgPipeline,
)
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, load_rgb_image
from img_eval.inference.registry import register_image_model
from img_eval.models._diffusers import add_request_generators, edit_pipeline, warn_unused_settings


def _sd_variant(model_path: str) -> str:
    p = model_path.lower()
    if "stable-diffusion-3" in p or "sd3" in p or "sd-3" in p:
        return "sd3"
    if "stable-diffusion-xl" in p or "sdxl" in p or "sd-xl" in p:
        return "sdxl"
    raise ValueError(f"stable_diffusion: cannot infer variant from model_path={model_path!r}")


_PIPELINE_CLASSES = {
    "sd3": (StableDiffusion3Pipeline, StableDiffusion3Img2ImgPipeline),
    "sdxl": (StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline),
}


@register_image_model("stable_diffusion")
class StableDiffusionModel(BaseImageModel):
    """Stability AI Stable Diffusion adapter (covers SD3 and SDXL families)."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        device: str = "auto",
        dtype: str = "auto",
        device_map: Any | None = None,
        trust_remote_code: bool = False,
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

        accelerator = self._setup_distributed(device)
        if accelerator.num_processes > 1:
            device_map = "cuda"

        self._variant = _sd_variant(model_path)
        t2i_cls, self._img2img_cls = _PIPELINE_CLASSES[self._variant]

        default_dtype = torch.float16 if self._variant == "sdxl" else torch.bfloat16
        load_kwargs = dict(pipeline_load_kwargs or {})
        load_kwargs["dtype"] = self._DTYPE_MAP.get(dtype, default_dtype)
        if trust_remote_code:
            load_kwargs["trust_remote_code"] = True
        if device_map is not None:
            load_kwargs["device_map"] = device_map

        self._dtype = load_kwargs["dtype"]
        self.pipeline = t2i_cls.from_pretrained(model_path, **load_kwargs)
        self._pipeline_call_params = set(inspect.signature(self.pipeline.__call__).parameters)

        if model_cpu_offload:
            self.pipeline.enable_model_cpu_offload(device=self.device)
        elif sequential_cpu_offload:
            self.pipeline.enable_sequential_cpu_offload(device=self.device)
        elif device_map is None:
            self.pipeline.to(self.device)
        if attention_slicing:
            self.pipeline.enable_attention_slicing()
        if vae_slicing:
            self.pipeline.enable_vae_slicing()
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

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []

        is_edit = any(r.conditioning_images for r in requests)

        if is_edit:
            if not hasattr(self, "_edit_pipeline"):
                self._edit_pipeline = edit_pipeline(self._img2img_cls, self.pipeline, self._dtype)
                self._edit_pipeline_call_params = set(inspect.signature(self._edit_pipeline.__call__).parameters)

            source_images = []
            for r in requests:
                if r.primary_conditioning_image is None:
                    raise ValueError(f"Edit request missing conditioning image for prompt_id={r.prompt_id or r.idx}")
                source_images.append(load_rgb_image(r.primary_conditioning_image))

            pipeline, params = self._edit_pipeline, self._edit_pipeline_call_params
            base = {
                "prompt": [r.prompt for r in requests],
                "image": source_images,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
                "negative_prompt": self.negative_prompt,
            }
        else:
            pipeline, params = self.pipeline, self._pipeline_call_params
            base = {
                "prompt": [r.prompt for r in requests],
                "width": self.width,
                "height": self.height,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
                "negative_prompt": self.negative_prompt,
            }

        call_kwargs = {k: v for k, v in base.items() if v is not None and k in params}
        call_kwargs.update(self.diffusers_kwargs)
        if "num_images_per_prompt" in params:
            call_kwargs["num_images_per_prompt"] = 1

        add_request_generators(call_kwargs, params, requests, self.device)
        images = list(pipeline(**call_kwargs).images)
        if len(images) != len(requests):
            raise RuntimeError(f"Pipeline returned {len(images)} images for {len(requests)} requests")
        return images
