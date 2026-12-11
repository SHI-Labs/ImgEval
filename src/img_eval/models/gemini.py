"""Google Gemini image models through the Gemini API's own REST interface (text-to-image).

The API's OpenAI-compatible endpoint serves only some of them and reports a declined prompt as an empty reply; this
interface serves all of them and names the reason.
"""

from __future__ import annotations

import base64
import os
from io import BytesIO
from typing import Any

import httpx
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, Refusal
from img_eval.inference.registry import register_image_model
from img_eval.models._api import call_with_retry, generate_concurrently

# finishReason values with which the API says that it made no image because of what was asked for or drawn
# (https://ai.google.dev/api/generate-content). Other reasons (OTHER, MAX_TOKENS, ...) are failures.
_REFUSAL_FINISH_REASONS = frozenset(
    {
        "NO_IMAGE",
        "SAFETY",
        "PROHIBITED_CONTENT",
        "BLOCKLIST",
        "SPII",
        "RECITATION",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
    }
)


def _image_or_refusal(reply: dict[str, Any]) -> Image.Image | Refusal:
    """The image of a ``generateContent`` reply, or the reason the API gives for not making one."""
    candidates = reply.get("candidates") or []
    for candidate in candidates:
        for part in (candidate.get("content") or {}).get("parts") or []:
            data = (part.get("inlineData") or {}).get("data")
            if data:
                return Image.open(BytesIO(base64.b64decode(data))).convert("RGB")
    block_reason = (reply.get("promptFeedback") or {}).get("blockReason")
    if block_reason:
        return Refusal(f"prompt blocked: {block_reason}")
    finish_reason = candidates[0].get("finishReason") if candidates else None
    if finish_reason in _REFUSAL_FINISH_REASONS:
        message = candidates[0].get("finishMessage")
        return Refusal(f"{finish_reason}: {message}" if message else finish_reason)
    raise RuntimeError(f"The Gemini API returned no image and no refusal (finishReason={finish_reason!r})")


def _generate_one(model: GeminiModel, request: Instance) -> Image.Image | Refusal:
    body = {"contents": [{"parts": [{"text": request.prompt}]}], "generationConfig": model.generation_config}

    def call() -> Image.Image | Refusal:
        response = model.client.post(f"/models/{model.model_path}:generateContent", json=body)
        if response.status_code != 200:
            try:
                error = response.json()["error"]
                detail = f"{error.get('status')}: {error.get('message')}"
            except (ValueError, KeyError, TypeError, AttributeError):
                detail = response.text[:500]
            raise RuntimeError(f"HTTP {response.status_code} from the Gemini API ({detail})")
        return _image_or_refusal(response.json())

    return call_with_retry(call, model.max_retries, model.retry_delay, request.prompt[:80])


@register_image_model("gemini")
class GeminiModel(BaseImageModel):
    """Gemini image models (``generateContent`` with image output only)."""

    # How the requests are carried, not what they ask for: a resumed run may change these and keeps its images.
    transport_settings = frozenset({"timeout", "max_retries", "retry_delay", "max_concurrent_requests"})

    def __init__(
        self,
        model_name: str,
        model_path: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        api_key: str | None = None,
        timeout: int = 120,
        max_retries: int = 5,
        retry_delay: float = 5.0,
        max_concurrent_requests: int = 8,
        aspect_ratio: str | None = None,
        image_size: str | None = None,
    ) -> None:
        super().__init__(model_name, model_path)
        api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        # The key travels in a header, so that no URL in a log or an error message carries it.
        self.client = httpx.Client(base_url=base_url.rstrip("/"), headers={"x-goog-api-key": api_key}, timeout=timeout)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.max_concurrent_requests = max_concurrent_requests
        image_config = {"aspectRatio": aspect_ratio, "imageSize": image_size}
        # Image output only: a model that may also answer in text describes some prompts instead of drawing them.
        self.generation_config: dict[str, Any] = {"responseModalities": ["IMAGE"]}
        if any(value is not None for value in image_config.values()):
            self.generation_config["imageConfig"] = {k: v for k, v in image_config.items() if v is not None}

    def generate(self, requests: list[Instance]) -> list[Image.Image | Refusal]:
        if not requests:
            return []
        if any(r.conditioning_images for r in requests):
            raise ValueError("gemini does not support image editing")
        return generate_concurrently(requests, lambda r: _generate_one(self, r), self.max_concurrent_requests)

    def close(self) -> None:
        self.client.close()
