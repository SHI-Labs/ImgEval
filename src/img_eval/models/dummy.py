"""Deterministic CPU-only adapter for smoke tests: no weights, GPU, or downloads.

Text-to-image requests return a solid color derived from the prompt; edit requests blend the first conditioning
image with that color, so multi-turn chains visibly depend on the previous turn. Not a real model.
"""

from __future__ import annotations

import hashlib

from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, load_rgb_image
from img_eval.inference.registry import register_image_model


def _prompt_color(prompt: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    return digest[0], digest[1], digest[2]


@register_image_model("dummy")
class DummyModel(BaseImageModel):
    """Smoke-test adapter; extra generation kwargs (steps, guidance, ...) are accepted and ignored."""

    def __init__(
        self,
        model_name: str,
        model_path: str = "none",
        width: int = 64,
        height: int = 64,
        **_ignored: object,
    ) -> None:
        super().__init__(model_name, model_path)
        self.width = int(width)
        self.height = int(height)

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        outputs: list[Image.Image] = []
        for request in requests:
            color = _prompt_color(request.prompt)
            if request.conditioning_images:
                source = load_rgb_image(request.primary_conditioning_image)
                outputs.append(Image.blend(source, Image.new("RGB", source.size, color), 0.5))
            else:
                outputs.append(Image.new("RGB", (self.width, self.height), color))
        return outputs
