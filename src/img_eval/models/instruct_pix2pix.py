"""InstructPix2Pix image editing adapter (covers IP2P and MagicBrush)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_instruct_pix2pix import (
    StableDiffusionInstructPix2PixPipeline,
)
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model
from img_eval.models._diffusers import (
    call_parameters,
    edit_sources,
    load_pipeline_kwargs,
    output_images,
    pipeline_call_kwargs,
    same_size_batches,
    warn_unused_settings,
)


def _load_single_file_unet_into_scaffold(model_path: str, sf_kwargs: dict) -> StableDiffusionInstructPix2PixPipeline:
    """Overlay a single-file IP2P UNet onto the canonical IP2P pipeline."""
    from diffusers.loaders.single_file_utils import convert_ldm_unet_checkpoint

    pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        "timbrooks/instruct-pix2pix", **sf_kwargs,
    )
    # Legacy SD .ckpt files use pickle; weights_only=False is required and scoped to this call.
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    converted_unet = convert_ldm_unet_checkpoint(ckpt, pipeline.unet.config)
    pipeline.unet.load_state_dict(converted_unet, strict=False)
    return pipeline


@register_image_model("instruct_pix2pix")
class InstructPix2PixModel(BaseImageModel):
    """InstructPix2Pix adapter (edit-only)."""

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
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        image_guidance_scale: float | None = None,
        negative_prompt: str | None = None,
        max_pixels: int = 1024 * 1024,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        load_kwargs, device_map = load_pipeline_kwargs(
            self, device=device, dtype=dtype, default_dtype=torch.float16, device_map=device_map,
            pipeline_load_kwargs=pipeline_load_kwargs,
        )
        # The SD safety checker replaces any image it flags with a black one, which would be scored as the model's edit.
        load_kwargs.update(safety_checker=None, requires_safety_checker=False)

        is_single_file = Path(model_path).suffix.lower() in {".ckpt", ".safetensors"}
        if is_single_file:
            from img_eval.models._transformers5_compat import install_all
            install_all()
            sf_kwargs = {k: v for k, v in load_kwargs.items() if k != "device_map"}
            self.pipeline = _load_single_file_unet_into_scaffold(model_path, sf_kwargs).to(self.device)
        else:
            self.pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(model_path, **load_kwargs)

        self._pipeline_call_params = call_parameters(self.pipeline)

        if model_cpu_offload:
            self.pipeline.enable_model_cpu_offload(device=self.device)
        elif sequential_cpu_offload:
            self.pipeline.enable_sequential_cpu_offload(device=self.device)
        elif device_map is None and not is_single_file:
            self.pipeline.to(self.device)
        if attention_slicing:
            self.pipeline.enable_attention_slicing()
        if vae_slicing:
            self.pipeline.enable_vae_slicing()
        self.pipeline.set_progress_bar_config(disable=True)

        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.image_guidance_scale = image_guidance_scale
        self.negative_prompt = negative_prompt
        self.max_pixels = int(max_pixels)
        self.diffusers_kwargs = dict(diffusers_kwargs or {})
        warn_unused_settings(self, type(self.pipeline).__name__, self._pipeline_call_params, {
            "num_inference_steps": num_inference_steps, "guidance_scale": guidance_scale,
            "image_guidance_scale": image_guidance_scale, "negative_prompt": negative_prompt,
        })

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []

        # The pipeline edits at the source's size (multiples of 8), and resizes a batch to its first image's size.
        sources = edit_sources(requests, self.max_pixels, multiple=8)
        images: list[Image.Image] = [None] * len(requests)  # type: ignore[list-item]
        for indices in same_size_batches(sources):
            batch = [requests[index] for index in indices]
            base = {
                "prompt": [r.prompt for r in batch],
                "image": [sources[index] for index in indices],
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
                "image_guidance_scale": self.image_guidance_scale,
                "negative_prompt": self.negative_prompt,
            }
            call_kwargs = pipeline_call_kwargs(
                self._pipeline_call_params, base, self.diffusers_kwargs, requests=batch, device=self.device
            )
            for index, image in zip(indices, output_images(self.pipeline(**call_kwargs), batch)):
                images[index] = image
        return images
