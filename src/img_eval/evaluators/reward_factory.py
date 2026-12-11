"""Factory for reward model instances."""

from __future__ import annotations

from img_eval.config import RewardConfig
from img_eval.evaluators.backends.base import BaseBackend
from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import get_reward_manifest


def build_reward_model(cfg: RewardConfig, backend: BaseBackend) -> BaseRewardModel:
    """Build reward model from typed reward config and selected inference backend.

    ``RewardConfig`` validation has already checked that the reward model supports ``cfg.inference_backend``.
    """
    return get_reward_manifest(cfg.backend).model_type.from_config(cfg=cfg, backend=backend)
