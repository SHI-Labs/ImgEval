"""Template for adding a new model adapter.

A plain diffusers pipeline needs no adapter: set ``adapter: diffusers`` and ``pipeline_class`` in the launch config
(``docs/models.md``, "Diffusers pipelines: no code").

Steps:
1. Copy this file to ``src/img_eval/models/<your_model>.py``.
2. Implement ``__init__`` and ``generate``.
3. The ``@register_image_model("<name>")`` decorator registers the adapter; a run imports only the file whose name
   literal matches ``generation.model_name``.

See ``docs/models.md`` for the full authoring guide.
"""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model


@register_image_model("your_model")
class YourModel(BaseImageModel):
    """Minimal custom model adapter."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        device: str = "auto",
        dtype: str = "auto",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 50,
        guidance_scale: float = 4.5,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name=model_name, model_path=model_path)
        # Bind this process to its Accelerate GPU when running on multiple GPUs.
        self._setup_distributed(device)
        self.width = width
        self.height = height
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.diffusers_kwargs = dict(diffusers_kwargs or {})

        torch_dtype = self._DTYPE_MAP.get(dtype, torch.bfloat16)
        _ = torch_dtype  # Pass into your pipeline loader below.

        # Replace this stub with a pipeline loader (see docs/models.md; call_parameters is in
        # img_eval.models._diffusers):
        #     self.pipeline = YourPipeline.from_pretrained(model_path, dtype=torch_dtype).to(self.device)
        #     self.pipeline.set_progress_bar_config(disable=True)
        #     self._pipeline_call_params = call_parameters(self.pipeline)
        self._pipeline_call_params: set[str] = set()

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []

        # Image editing: branch on ``request.conditioning_images`` and pass the input images
        # to your pipeline (see ``src/img_eval/models/flux.py`` or ``src/img_eval/models/qwen_image.py``).

        base = {
            "prompt": [r.prompt for r in requests],
            "width": self.width,
            "height": self.height,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
        }
        # Only pass kwargs the pipeline actually accepts, then merge user passthrough.
        call_kwargs = {k: v for k, v in base.items() if v is not None and k in self._pipeline_call_params}
        call_kwargs.update(self.diffusers_kwargs)
        # Seed each request separately so batching cannot change its starting noise.
        if "generator" in self._pipeline_call_params:
            call_kwargs["generator"] = [torch.Generator(device=self.device).manual_seed(r.seed) for r in requests]

        # images = list(self.pipeline(**call_kwargs).images)
        images: list[Image.Image] = [Image.new("RGB", (self.width, self.height)) for _ in requests]

        if len(images) != len(requests):
            raise RuntimeError(f"Pipeline returned {len(images)} images for {len(requests)} requests")
        return images
