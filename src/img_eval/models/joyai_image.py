"""JoyAI-Image (JD) unified text-to-image and image editing model."""

from __future__ import annotations

from typing import Any

import torch
from diffusers.pipelines.joyimage.pipeline_joyimage_edit import JoyImageEditPipeline
from diffusers.pipelines.joyimage.pipeline_joyimage_edit_plus import JoyImageEditPlusPipeline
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

_MAX_PLUS_REFERENCES = 5


def _is_plus_model(model_path: str) -> bool:
    return "plus" in model_path.lower()


def _reference_payload(request: Instance, is_plus: bool) -> dict[str, Any]:
    request_id = request.prompt_id or request.idx
    sources = [load_rgb_image(c.image) for c in request.conditioning_images]
    if not sources:
        raise ValueError(f"Edit request missing conditioning image for prompt_id={request_id}")
    if is_plus:
        if len(sources) > _MAX_PLUS_REFERENCES:
            raise ValueError(
                f"JoyAI-Image-Edit-Plus accepts 1-{_MAX_PLUS_REFERENCES} reference images, "
                f"got {len(sources)} for prompt_id={request_id}"
            )
        return {"images": sources}
    if len(sources) > 1:
        raise ValueError(
            f"JoyAI-Image-Edit accepts a single source image, got {len(sources)} for prompt_id={request_id}; "
            "use jdopensource/JoyAI-Image-Edit-Plus-Diffusers for multi-reference editing"
        )
    return {"image": sources[0]}


@register_image_model("joyai_image")
class JoyAIImageModel(BaseImageModel):
    """Diffusers JoyAI-Image adapter: T2I plus single-image (Edit) or multi-reference (Edit-Plus) editing."""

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
        width: int | None = None,
        height: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        negative_prompt: str | None = None,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        self._is_plus = _is_plus_model(model_path)

        load_kwargs, device_map = load_pipeline_kwargs(
            self, device=device, dtype=dtype, default_dtype=torch.bfloat16, device_map=device_map,
            pipeline_load_kwargs=pipeline_load_kwargs,
        )

        pipeline_cls = JoyImageEditPlusPipeline if self._is_plus else JoyImageEditPipeline
        self.pipeline = pipeline_cls.from_pretrained(model_path, **load_kwargs)
        self._pipeline_call_params = call_parameters(self.pipeline)

        place_pipeline(
            self.pipeline, self.device, device_map=device_map, model_cpu_offload=model_cpu_offload,
            sequential_cpu_offload=sequential_cpu_offload,
        )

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

        params = self._pipeline_call_params
        sampling = {
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "negative_prompt": self.negative_prompt,
        }
        is_edit = any(r.conditioning_images for r in requests)

        if is_edit or not self._is_plus:
            # One request per call. Edits: both pipelines pick one output size per call (Edit from its source image,
            # Edit-Plus from the last reference), so mixed aspect ratios cannot share a call. Edit T2I: its transformer
            # has no text mask, so zero-padding prompts to the longest one in a batch would change each image.
            images: list[Image.Image] = []
            for r in requests:
                payload = {"prompt": r.prompt, **sampling}
                if is_edit:
                    payload.update(_reference_payload(r, self._is_plus))
                else:
                    payload.update(width=self.width, height=self.height)
                call_kwargs = pipeline_call_kwargs(
                    params, payload, self.diffusers_kwargs, requests=[r], device=self.device
                )
                outputs = list(self.pipeline(**call_kwargs).images)
                if len(outputs) != 1:
                    raise RuntimeError(f"Pipeline returned {len(outputs)} images for 1 request")
                images.extend(outputs)
            return images

        # Edit-Plus masks text padding, so text-to-image prompts can share a call.
        payload = {
            "prompt": [r.prompt for r in requests],
            "width": self.width,
            "height": self.height,
            **sampling,
        }
        call_kwargs = pipeline_call_kwargs(
            params, payload, self.diffusers_kwargs, requests=requests, device=self.device
        )
        return output_images(self.pipeline(**call_kwargs), requests)
