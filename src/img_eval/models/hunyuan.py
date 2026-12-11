"""Tencent Hunyuan diffusers pipelines (HunyuanDiT, HunyuanImage-2.1)."""

from __future__ import annotations

import inspect
import re
from typing import Any

import torch
from diffusers.pipelines.hunyuan_image.pipeline_hunyuanimage import HunyuanImagePipeline
from diffusers.pipelines.hunyuandit.pipeline_hunyuandit import HunyuanDiTPipeline
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model
from img_eval.models._diffusers import add_request_generators, warn_unused_settings


def _hunyuan_variant(model_path: str) -> str:
    p = model_path.lower()
    if re.search(r"hunyuanimage[-_]?2", p):
        return "image21"  # HunyuanImage-2.1 — diffusers DiT (HunyuanImagePipeline)
    if "hunyuanimage" in p:
        raise ValueError(
            f"hunyuan runs HunyuanDiT and HunyuanImage-2.1 diffusers checkpoints; {model_path} is not one of them"
        )
    return "dit"  # HunyuanDiT family — diffusers DiT


@register_image_model("hunyuan")
class HunyuanModel(BaseImageModel):
    """Tencent Hunyuan adapter (HunyuanDiT-v1.x and HunyuanImage-2.1 diffusers pipelines)."""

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
        # guidance_scale sets HunyuanImage-2.1's guiders / distilled guidance
        width: int | None = None,
        height: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        negative_prompt: str | None = None,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        accelerator = self._setup_distributed(device)
        if accelerator.num_processes > 1 and device_map is None:
            device_map = "cuda"

        self._variant = _hunyuan_variant(model_path)
        self.diffusers_kwargs = dict(diffusers_kwargs or {})
        self._distilled_guidance = False

        if self._variant == "image21" and model_path.lower().startswith("tencent/"):
            raise ValueError(
                f"{model_path} uses Tencent's own checkpoint layout; load the diffusers conversion "
                "hunyuanvideo-community/HunyuanImage-2.1-Diffusers (or -Distilled-Diffusers) instead"
            )
        pipeline_cls = HunyuanDiTPipeline if self._variant == "dit" else HunyuanImagePipeline
        default_dtype = torch.float16 if self._variant == "dit" else torch.bfloat16
        load_kwargs = dict(pipeline_load_kwargs or {})
        load_kwargs["dtype"] = self._DTYPE_MAP.get(dtype, default_dtype)
        if device_map is not None:
            load_kwargs["device_map"] = device_map

        self.pipeline = pipeline_cls.from_pretrained(model_path, **load_kwargs)
        self._pipeline_call_params = set(inspect.signature(self.pipeline.__call__).parameters)

        if self._variant == "image21":
            # HunyuanImage-2.1 sets its CFG strength on the guider components; the guidance-distilled checkpoint
            # has no guiders and takes `distilled_guidance_scale` per call instead.
            self._distilled_guidance = bool(self.pipeline.transformer.config.guidance_embeds)
            if guidance_scale is not None and not self._distilled_guidance:
                for name in ("guider", "ocr_guider"):
                    guider = getattr(self.pipeline, name, None)
                    if guider is not None:
                        setattr(self.pipeline, name, guider.new(guidance_scale=guidance_scale))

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
        # HunyuanImage-2.1 takes guidance_scale through its guiders or as distilled_guidance_scale (see above).
        accepted = self._pipeline_call_params | ({"guidance_scale"} if self._variant == "image21" else set())
        warn_unused_settings(self, type(self.pipeline).__name__, accepted, {
            "width": width, "height": height, "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale, "negative_prompt": negative_prompt,
        })

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []

        if any(r.conditioning_images for r in requests):
            variant_name = "DiT variant" if self._variant == "dit" else "HunyuanImage-2.1"
            raise ValueError(f"hunyuan ({variant_name}) does not support image editing")

        negative_prompt = self.negative_prompt
        if self._variant == "image21" and isinstance(negative_prompt, str):
            # HunyuanImagePipeline does not broadcast one negative prompt over a batch of prompts.
            negative_prompt = [negative_prompt] * len(requests)
        base = {
            "prompt": [r.prompt for r in requests],
            "width": self.width,
            "height": self.height,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "distilled_guidance_scale": self.guidance_scale if self._distilled_guidance else None,
            "negative_prompt": negative_prompt,
        }
        call_kwargs = {k: v for k, v in base.items() if v is not None and k in self._pipeline_call_params}
        call_kwargs.update(self.diffusers_kwargs)
        if "num_images_per_prompt" in self._pipeline_call_params:
            call_kwargs["num_images_per_prompt"] = 1

        add_request_generators(call_kwargs, self._pipeline_call_params, requests, self.device)
        images = list(self.pipeline(**call_kwargs).images)
        if len(images) != len(requests):
            raise RuntimeError(f"Pipeline returned {len(images)} images for {len(requests)} requests")
        return images
