"""OpenAI-compatible image generation model adapter."""

from __future__ import annotations

import base64
import os
from io import BytesIO
from typing import Any

import httpx
import openai
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, Refusal, load_rgb_image
from img_eval.inference.registry import register_image_model
from img_eval.models._api import call_with_retry, generate_concurrently

# The error codes with which OpenAI's API rejects a prompt that its safety system blocks (HTTP 400).
_REFUSAL_CODES = frozenset({"moderation_blocked", "content_policy_violation"})
# Google's OpenAI-compatible endpoint answers a prompt its model declines with HTTP 200 and no image, without a reason.
_NO_IMAGE = "the API answered without an image and without an error"


def _decode_api_response(data: Any, timeout: Any) -> Image.Image:
    # GPT image models always return base64; DALL-E style servers return a URL unless asked for b64_json.
    if getattr(data, "b64_json", None):
        return Image.open(BytesIO(base64.b64decode(data.b64_json))).convert("RGB")
    if getattr(data, "url", None):
        resp = httpx.get(data.url, timeout=timeout)
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGB")
    raise RuntimeError("The images API returned neither b64_json nor url")


def _refusal(error: openai.BadRequestError) -> Refusal | None:
    """The provider's refusal, if that is what this error reports."""
    if error.code not in _REFUSAL_CODES:
        return None
    message = error.body.get("message") if isinstance(error.body, dict) else None
    return Refusal(f"{error.code}: {message}" if message else str(error.code))


def _generate_one(model: OpenAICompatibleModel, request: Instance, edit: bool) -> Image.Image | Refusal:
    kwargs: dict[str, Any] = {"model": model.model_path, "prompt": request.prompt, "n": 1}
    if edit:
        source = request.primary_conditioning_image
        if source is None:
            raise ValueError(
                f"Edit request missing conditioning image for prompt_id={request.prompt_id or request.idx}"
            )
        buf = BytesIO()
        load_rgb_image(source).save(buf, format="PNG")
        # A bare buffer is uploaded as application/octet-stream, which the OpenAI API rejects.
        kwargs["image"] = ("source.png", buf.getvalue(), "image/png")
    # response_format only when set: GPT image models reject it (they always return base64).
    settings = {"response_format": model.response_format, "size": model.size, "quality": model.quality}
    if not edit:
        settings["style"] = model.style
    kwargs.update({key: value for key, value in settings.items() if value is not None})
    if model.extra_body:
        kwargs["extra_body"] = model.extra_body
    api_call = model.client.images.edit if edit else model.client.images.generate

    def call() -> Any | Refusal:
        try:
            response = api_call(**kwargs)
        except openai.BadRequestError as error:
            refusal = _refusal(error)
            if refusal is None:
                raise
            return refusal
        return response if response.data else Refusal(_NO_IMAGE)

    description = f"edit:{request.prompt[:80]}" if edit else request.prompt[:80]
    response = call_with_retry(call, model.max_retries, model.retry_delay, description)
    if isinstance(response, Refusal):
        return response
    return _decode_api_response(response.data[0], model.client.timeout)


@register_image_model("openai_compatible")
class OpenAICompatibleModel(BaseImageModel):
    """OpenAI-compatible image generation adapter (OpenAI, Azure OpenAI, third-party endpoints)."""

    # How the requests are carried, not what they ask for: a resumed run may change these and keeps its images.
    transport_settings = frozenset({"timeout", "max_retries", "retry_delay", "max_concurrent_requests"})

    def __init__(
        self,
        model_name: str,
        model_path: str,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: int = 120,
        max_retries: int = 5,
        retry_delay: float = 5.0,
        max_concurrent_requests: int = 8,
        size: str | None = None,
        quality: str | None = None,
        style: str | None = None,
        response_format: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        base_url = base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")

        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.max_concurrent_requests = max_concurrent_requests
        self.size = size
        self.quality = quality
        self.style = style
        self.response_format = response_format
        self.extra_body = extra_body or {}

    def generate(self, requests: list[Instance]) -> list[Image.Image | Refusal]:
        if not requests:
            return []
        edit = any(r.conditioning_images for r in requests)
        return generate_concurrently(requests, lambda r: _generate_one(self, r, edit), self.max_concurrent_requests)
