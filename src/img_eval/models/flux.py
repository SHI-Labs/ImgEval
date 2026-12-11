"""Flux image generation model."""

from __future__ import annotations

from typing import Any

import torch
from diffusers.pipelines.flux.pipeline_flux import FluxPipeline
from diffusers.pipelines.flux.pipeline_flux_img2img import FluxImg2ImgPipeline
from diffusers.pipelines.flux.pipeline_flux_kontext import FluxKontextPipeline
from diffusers.pipelines.flux2.pipeline_flux2 import Flux2Pipeline
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from peft import PeftModel
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, load_rgb_image
from img_eval.inference.registry import register_image_model
from img_eval.models._diffusers import (
    call_parameters,
    edit_pipeline,
    load_pipeline_kwargs,
    output_images,
    pipeline_call_kwargs,
    place_pipeline,
    warn_unused_settings,
)


def _flux_pipeline_cls(model_path: str) -> type:
    p = model_path.lower()
    if "flux.2" in p or "flux2" in p:
        return Flux2KleinPipeline if "klein" in p else Flux2Pipeline
    if "kontext" in p:
        return FluxKontextPipeline
    return FluxPipeline


@register_image_model("flux")
class FluxModel(BaseImageModel):
    """Diffusers Flux model adapter."""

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
        true_cfg_scale: float | None = None,
        negative_prompt: str | None = None,
        lora_path: str | None = None,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        load_kwargs, device_map = load_pipeline_kwargs(
            self, device=device, dtype=dtype, default_dtype=torch.bfloat16, device_map=device_map,
            pipeline_load_kwargs=pipeline_load_kwargs,
        )

        # FLUX.2-dev (32B) needs sequential CPU offload to fit on a single 80GB GPU.
        _mp = str(model_path).lower()
        if ("flux.2-dev" in _mp or "flux2-dev" in _mp) and not (model_cpu_offload or sequential_cpu_offload):
            sequential_cpu_offload = True

        self._pipeline_cls = _flux_pipeline_cls(model_path)
        self._dtype = load_kwargs["dtype"]
        self.pipeline = self._pipeline_cls.from_pretrained(model_path, **load_kwargs)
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
        self.true_cfg_scale = true_cfg_scale
        self.negative_prompt = negative_prompt
        self.diffusers_kwargs = dict(diffusers_kwargs or {})
        warn_unused_settings(self, type(self.pipeline).__name__, self._pipeline_call_params, {
            "width": width, "height": height, "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale, "true_cfg_scale": true_cfg_scale, "negative_prompt": negative_prompt,
        })

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []

        is_edit = any(r.conditioning_images for r in requests)

        if is_edit and self._pipeline_cls in (Flux2Pipeline, Flux2KleinPipeline):
            # FLUX.2 edits by conditioning on reference images. `image` is one reference set shared by the whole
            # batch, so each edit is its own call; the output size follows the first reference (the source image).
            images: list[Image.Image] = []
            for r in requests:
                if not r.conditioning_images:
                    raise ValueError(f"Edit request missing conditioning image for prompt_id={r.prompt_id or r.idx}")
                payload = {
                    "prompt": r.prompt,
                    "image": [load_rgb_image(c.image) for c in r.conditioning_images],
                    "num_inference_steps": self.num_inference_steps,
                    "guidance_scale": self.guidance_scale,
                }
                call_kwargs = pipeline_call_kwargs(
                    self._pipeline_call_params, payload, self.diffusers_kwargs, requests=[r], device=self.device
                )
                outputs = list(self.pipeline(**call_kwargs).images)
                if len(outputs) != 1:
                    raise RuntimeError(f"Pipeline returned {len(outputs)} images for 1 edit request")
                images.extend(outputs)
            return images

        if is_edit:
            source_images = []
            for r in requests:
                if r.primary_conditioning_image is None:
                    raise ValueError(f"Edit request missing conditioning image for prompt_id={r.prompt_id or r.idx}")
                source_images.append(load_rgb_image(r.primary_conditioning_image))

            if self._pipeline_cls is FluxKontextPipeline:
                pipeline, params = self.pipeline, self._pipeline_call_params
            else:
                if not hasattr(self, "_edit_pipeline"):
                    self._edit_pipeline = edit_pipeline(FluxImg2ImgPipeline, self.pipeline, self._dtype)
                    self._edit_pipeline_call_params = call_parameters(self._edit_pipeline)
                pipeline, params = self._edit_pipeline, self._edit_pipeline_call_params

            base = {
                "prompt": [r.prompt for r in requests],
                "image": source_images,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
                "true_cfg_scale": self.true_cfg_scale,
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
                "true_cfg_scale": self.true_cfg_scale,
                "negative_prompt": self.negative_prompt,
            }

        call_kwargs = pipeline_call_kwargs(params, base, self.diffusers_kwargs, requests=requests, device=self.device)

        return output_images(pipeline(**call_kwargs), requests)
