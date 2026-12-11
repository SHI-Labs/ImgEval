"""Qwen Image generation and editing model."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
from diffusers.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit import QwenImageEditPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_img2img import QwenImageImg2ImgPipeline
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import QwenImage21Pipeline
from PIL import Image, ImageOps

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


def _qwen_image_pipeline_cls(model_path: str) -> type:
    p = model_path.lower()
    if "layered" in p:
        raise NotImplementedError(
            "Qwen-Image-Layered requires QwenImageLayeredPipeline (not yet supported)"
        )
    # Qwen-Image 2.1 is one checkpoint for both T2I and (multi-reference) editing.
    if re.search(r"qwen[-_]?image[-_]?2\.1", p):
        return QwenImage21Pipeline
    if "edit" in p:
        # Edit-Plus variants carry a date suffix (e.g. Edit-2509, Edit-2511).
        if re.search(r"edit-\d{4}", p):
            return QwenImageEditPlusPipeline
        return QwenImageEditPipeline
    return QwenImagePipeline


def _is_edit_pipeline_cls(cls: type) -> bool:
    return cls is QwenImageEditPipeline or cls is QwenImageEditPlusPipeline


def _load_condition_image(payload: str | Image.Image) -> Image.Image:
    """Like `load_rgb_image`, but keeps transparency: Qwen-Image 2.1's 4-channel VAE reads the alpha channel."""
    if isinstance(payload, Image.Image):
        image = ImageOps.exif_transpose(payload)
    else:
        with Image.open(Path(payload)) as opened:
            image = ImageOps.exif_transpose(opened)
    has_alpha = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
    return image.convert("RGBA" if has_alpha else "RGB")


def _flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite an RGBA output onto white, the background Qwen-Image 2.1's own encoder assumes."""
    if image.mode != "RGBA":
        return image
    flattened = Image.new("RGB", image.size, (255, 255, 255))
    flattened.paste(image, mask=image.getchannel("A"))
    return flattened


@register_image_model("qwen_image")
class QwenImageModel(BaseImageModel):
    """Diffusers Qwen Image model adapter (T2I and Edit, incl. Qwen-Image 2.1)."""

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
        keep_alpha: bool = False,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        self._pipeline_cls = _qwen_image_pipeline_cls(model_path)
        self._is_edit = _is_edit_pipeline_cls(self._pipeline_cls)

        load_kwargs, device_map = load_pipeline_kwargs(
            self, device=device, dtype=dtype, default_dtype=torch.float16, device_map=device_map,
            pipeline_load_kwargs=pipeline_load_kwargs,
        )

        self._dtype = load_kwargs["dtype"]
        self.pipeline = self._pipeline_cls.from_pretrained(model_path, **load_kwargs)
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
        self.keep_alpha = bool(keep_alpha)
        self.diffusers_kwargs = dict(diffusers_kwargs or {})
        warn_unused_settings(self, type(self.pipeline).__name__, self._pipeline_call_params, {
            "width": width, "height": height, "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale, "true_cfg_scale": true_cfg_scale, "negative_prompt": negative_prompt,
        })

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []

        is_edit = any(r.conditioning_images for r in requests)

        if self._pipeline_cls is QwenImage21Pipeline:
            params = self._pipeline_call_params
            sampling = {
                "num_inference_steps": self.num_inference_steps,
                "true_cfg_scale": self.true_cfg_scale,
                "negative_prompt": self.negative_prompt,
            }
            if is_edit:
                # `image` is one condition set shared by the whole batch, so each edit is its own call; the output
                # size follows the last condition image's aspect ratio.
                images: list[Image.Image] = []
                for r in requests:
                    if not r.conditioning_images:
                        raise ValueError(
                            f"Edit request missing conditioning image for prompt_id={r.prompt_id or r.idx}"
                        )
                    payload = {
                        "prompt": r.prompt,
                        "image": [_load_condition_image(c.image) for c in r.conditioning_images],
                        **sampling,
                    }
                    call_kwargs = pipeline_call_kwargs(
                        params, payload, self.diffusers_kwargs, requests=[r], device=self.device
                    )
                    outputs = list(self.pipeline(**call_kwargs).images)
                    if len(outputs) != 1:
                        raise RuntimeError(f"Pipeline returned {len(outputs)} images for 1 edit request")
                    images.extend(outputs)
            else:
                payload = {
                    "prompt": [r.prompt for r in requests],
                    "width": self.width,
                    "height": self.height,
                    **sampling,
                }
                kwargs = pipeline_call_kwargs(
                    params, payload, self.diffusers_kwargs, requests=requests, device=self.device
                )
                if isinstance(kwargs.get("negative_prompt"), str):
                    # QwenImage21Pipeline requires one negative prompt per batch item.
                    kwargs["negative_prompt"] = [kwargs["negative_prompt"]] * len(requests)
                images = list(self.pipeline(**kwargs).images)
                if len(images) != len(requests):
                    raise RuntimeError(f"Pipeline returned {len(images)} images for {len(requests)} requests")
            return images if self.keep_alpha else [_flatten_alpha(image) for image in images]

        if is_edit and not self._is_edit:
            # T2I model with conditioning: convert to QwenImageImg2ImgPipeline
            if not hasattr(self, "_edit_pipeline"):
                self._edit_pipeline = edit_pipeline(QwenImageImg2ImgPipeline, self.pipeline, self._dtype)
                self._edit_pipeline_call_params = call_parameters(self._edit_pipeline)

            source_images = []
            for r in requests:
                if r.primary_conditioning_image is None:
                    raise ValueError(
                        f"Edit request missing conditioning image for prompt_id={r.prompt_id or r.idx}"
                    )
                source_images.append(load_rgb_image(r.primary_conditioning_image))

            pipeline, params = self._edit_pipeline, self._edit_pipeline_call_params
            base: dict[str, Any] = {
                "prompt": [r.prompt for r in requests],
                "image": source_images,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
                "true_cfg_scale": self.true_cfg_scale,
                "negative_prompt": self.negative_prompt,
            }
        elif is_edit and self._pipeline_cls is QwenImageEditPlusPipeline:
            # Edit-Plus (2509/2511) reads `image` as references shared by every prompt of the call: one call per edit,
            # with that request's own references.
            images = []
            for r in requests:
                if not r.conditioning_images:
                    raise ValueError(f"Edit request missing conditioning image for prompt_id={r.prompt_id or r.idx}")
                base = {
                    "prompt": r.prompt,
                    "image": [load_rgb_image(c.image) for c in r.conditioning_images],
                    "num_inference_steps": self.num_inference_steps,
                    "guidance_scale": self.guidance_scale,
                    "true_cfg_scale": self.true_cfg_scale,
                    "negative_prompt": self.negative_prompt,
                }
                call_kwargs = pipeline_call_kwargs(
                    self._pipeline_call_params, base, self.diffusers_kwargs, requests=[r], device=self.device
                )
                images.extend(output_images(self.pipeline(**call_kwargs), [r]))
            return images
        elif is_edit and self._is_edit:
            # Dedicated edit model (QwenImageEditPipeline)
            source_images = []
            for r in requests:
                if r.primary_conditioning_image is None:
                    raise ValueError(
                        f"Edit request missing conditioning image for prompt_id={r.prompt_id or r.idx}"
                    )
                source_images.append(load_rgb_image(r.primary_conditioning_image))

            pipeline, params = self.pipeline, self._pipeline_call_params
            base = {
                "prompt": [r.prompt for r in requests],
                "image": source_images,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
                "true_cfg_scale": self.true_cfg_scale,
                "negative_prompt": self.negative_prompt,
            }
        elif not is_edit and self._is_edit:
            raise ValueError(
                "qwen_image edit model requires a conditioning image for editing; "
                "use a T2I model_path (e.g. Qwen/Qwen-Image-2512) for text-to-image"
            )
        else:
            # T2I generation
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
