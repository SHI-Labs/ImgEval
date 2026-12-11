"""Deterministic CPU-only reward backend for smoke tests; not a quality metric.

Scores normalized mean grayscale intensity without loading model weights.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PIL import Image, ImageStat

from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model

if TYPE_CHECKING:
    from img_eval.config import RewardConfig
    from img_eval.evaluators.backends.base import BaseBackend


@register_reward_model("dummy", supported_inference_backends=("accelerate",))
class DummyRewardModel(BaseRewardModel):
    @classmethod
    def from_config(cls, cfg: RewardConfig, backend: BaseBackend) -> DummyRewardModel:
        return cls()

    def score(self, prompts: list[str], images: list[Image.Image]) -> list[float]:
        return [round(ImageStat.Stat(image.convert("L")).mean[0] / 255.0, 6) for image in images]
