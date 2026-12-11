"""Inference backend for a reward model: in-process (Accelerate) or an OpenAI-compatible endpoint."""

from __future__ import annotations

from img_eval.config import RewardConfig
from img_eval.evaluators.backends.accelerate_backend import AccelerateBackend
from img_eval.evaluators.backends.base import BaseBackend
from img_eval.evaluators.backends.openai_backend import OpenAIBackend


def build_reward_backend(cfg: RewardConfig) -> BaseBackend:
    """``RewardConfig`` validation has already checked that the reward model supports this inference backend."""
    if cfg.inference_backend == "openai":
        if cfg.openai is None:
            raise ValueError("benchmark.reward_model.openai must be configured when inference_backend='openai'")
        return OpenAIBackend(cfg.openai)
    return AccelerateBackend(cfg)
