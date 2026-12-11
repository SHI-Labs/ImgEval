"""UnifiedReward point-wise image-generation scorer via OpenAI-compatible backend."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from PIL import Image

from img_eval.evaluators.backends.base import BackendRequest, BackendResponse, BaseBackend
from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model

if TYPE_CHECKING:
    from img_eval.config import RewardConfig

_FLOAT_RE = r"([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)"
_ALIGNMENT_RE = re.compile(rf"alignment\s*score(?:\s*\([^)]*\))?\s*:\s*{_FLOAT_RE}", flags=re.IGNORECASE)
_COHERENCE_RE = re.compile(rf"coherence\s*score(?:\s*\([^)]*\))?\s*:\s*{_FLOAT_RE}", flags=re.IGNORECASE)
_STYLE_RE = re.compile(rf"style\s*score(?:\s*\([^)]*\))?\s*:\s*{_FLOAT_RE}", flags=re.IGNORECASE)
_COLON_FLOAT_RE = re.compile(_FLOAT_RE)


# The system prompt is the one of inference_qwen/image_generation/qwen_point_score_ACS_image_generation.py in
# https://github.com/CodeGoat24/UnifiedReward, under the MIT License: Copyright (c) 2025 Yibin Wang. The license text
# is in THIRD_PARTY_NOTICES.md.
_UNIFIEDREWARD_SYSTEM_PROMPT = (
    "You are presented with a generated image and its associated text caption. "
    "Your task is to analyze the image across multiple dimensions in relation to the caption. Specifically:\n"
    "Provide overall assessments for the image along the following axes (each rated from 1 to 5):\n"
    "- Alignment Score: How well the image matches the caption in terms of content.\n"
    "- Coherence Score: How logically consistent the image is "
    "(absence of visual glitches, object distortions, etc.).\n"
    "- Style Score: How aesthetically appealing the image looks, regardless of caption accuracy.\n\n"
    "Output your evaluation using the format below:\n\n"
    "Alignment Score (1-5): X\n"
    "Coherence Score (1-5): Y\n"
    "Style Score (1-5): Z"
)


def _build_pointwise_user_caption(prompt: str) -> str:
    return f"Text Caption: [{prompt}]"


def _extract_three_scores(text: str) -> tuple[float, float, float]:
    alignment_match = _ALIGNMENT_RE.search(text)
    coherence_match = _COHERENCE_RE.search(text)
    style_match = _STYLE_RE.search(text)
    if alignment_match and coherence_match and style_match:
        return (
            float(alignment_match.group(1)),
            float(coherence_match.group(1)),
            float(style_match.group(1)),
        )

    colon_values: list[float] = []
    for line in text.splitlines():
        _, has_colon, right = line.partition(":")
        if not has_colon:
            continue
        match = _COLON_FLOAT_RE.search(right)
        if match is None:
            continue
        colon_values.append(float(match.group(1)))

    if len(colon_values) >= 3:
        return colon_values[0], colon_values[1], colon_values[2]

    snippet = " ".join(text.split())[:240]
    raise ValueError(
        "UnifiedReward response is missing required point scores "
        f"(alignment/coherence/style). response_snippet={snippet!r}"
    )


@register_reward_model("unifiedreward", supported_inference_backends=("openai",))
class UnifiedRewardModel(BaseRewardModel):
    """UnifiedReward scorer that averages alignment/coherence/style point scores."""

    def __init__(
        self,
        temperature: float = 0.0,
        max_new_tokens: int = 4096,
    ) -> None:
        self._temperature = float(temperature)
        self._max_new_tokens = max(1, int(max_new_tokens))

    @classmethod
    def from_config(cls, cfg: RewardConfig, backend: BaseBackend) -> UnifiedRewardModel:
        if not backend.supports_operation("chat_completion"):
            raise TypeError(
                "reward_model.backend='unifiedreward' requires OpenAI-compatible backend "
                "when inference_backend='openai'"
            )

        kwargs = cfg.backend_kwargs

        return cls(
            temperature=float(kwargs.get("temperature", 0.0)),
            max_new_tokens=int(kwargs.get("max_new_tokens", 4096)),
        )

    def build_backend_request(self, request_id: str, prompt: str, image: Image.Image) -> BackendRequest:
        payload: dict[str, Any] = {
            "messages": [
                {
                    "role": "system",
                    "content": _UNIFIEDREWARD_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image_pil", "image": image},
                        {"type": "text", "text": _build_pointwise_user_caption(str(prompt))},
                    ],
                },
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_new_tokens,
        }

        return BackendRequest(request_id=request_id, operation="chat_completion", payload=payload)

    def parse_backend_response(self, response: BackendResponse) -> float:
        text = str(response.text or "").strip()
        if not text:
            if response.score is not None:
                return float(response.score)
            raise ValueError(f"UnifiedReward response is empty for request_id={response.request_id}")

        alignment, coherence, style = _extract_three_scores(text)
        return float((alignment + coherence + style) / 3.0)
