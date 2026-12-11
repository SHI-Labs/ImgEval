"""DreamSim diversity reward model."""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from filelock import FileLock
from PIL import Image

from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model

if TYPE_CHECKING:
    from img_eval.config import RewardConfig
    from img_eval.evaluators.backends.base import BaseBackend


@contextmanager
def _without_torch_hub_fork_check() -> Iterator[None]:
    """Skip torch.hub fork validation for DreamSim's fixed DINO repository.

    On a cache miss the GitHub API check can fail under rate limits; restore the check after loading.
    """
    original = getattr(torch.hub, "_validate_not_a_forked_repo", None)
    if original is None:
        yield
        return
    torch.hub._validate_not_a_forked_repo = lambda *args, **kwargs: None
    try:
        yield
    finally:
        torch.hub._validate_not_a_forked_repo = original


@register_reward_model("dreamsim", supported_inference_backends=("accelerate",))
class DreamSimRewardModel(BaseRewardModel):
    """Groupwise diversity scorer using DreamSim perceptual embeddings."""

    groups_by_prompt = True
    required_packages = ("dreamsim",)
    install_command = "python -m pip install -e .  # dreamsim is one of img_eval's base dependencies"

    def __init__(
        self,
        device: str = "auto",
        batch_size: int = 9999,
        cache_dir: str | None = None,
    ) -> None:
        from dreamsim import dreamsim

        self.device = self._resolve_device(device)
        self.batch_size = batch_size
        self._cache_dir = cache_dir or os.path.expanduser("~/.cache/dreamsim")
        os.makedirs(self._cache_dir, exist_ok=True)
        # Serialize downloads across ranks to prevent concurrent writes to the shared cache.
        with FileLock(os.path.join(self._cache_dir, ".img_eval_download.lock")), _without_torch_hub_fork_check():
            self._model, self._preprocess = dreamsim(
                pretrained=True,
                device=self.device,
                cache_dir=self._cache_dir,
            )
        self._model.eval()

    @classmethod
    def from_config(cls, cfg: RewardConfig, backend: BaseBackend) -> DreamSimRewardModel:
        kwargs = cfg.backend_kwargs
        return cls(
            device=str(kwargs.get("device", cfg.device)),
            batch_size=int(kwargs.get("batch_size", cfg.batch_size)),
            cache_dir=str(kwargs.get("cache_dir", "")) or None,
        )

    @torch.no_grad()
    def score(self, prompts: list[str], images: list[Image.Image]) -> list[float]:
        # Group indices by prompt text.
        prompt_to_indices: dict[str, list[int]] = defaultdict(list)
        for idx, prompt in enumerate(prompts):
            prompt_to_indices[prompt].append(idx)

        # Embed the images batch_size at a time (a call can hold every image of the benchmark).
        chunk = max(1, int(self.batch_size))
        all_embeddings = torch.cat(
            [
                self._model.embed(
                    torch.cat([self._preprocess(img.convert("RGB")) for img in images[start : start + chunk]], dim=0)
                    .to(self.device)
                )
                for start in range(0, len(images), chunk)
            ],
            dim=0,
        )  # [N, D]

        # Compute per-prompt diversity and broadcast to each image.
        scores = [0.0] * len(prompts)
        for prompt, indices in prompt_to_indices.items():
            n = len(indices)
            if n < 2:
                continue

            group_emb = all_embeddings[indices]  # [G, D]
            cos = F.cosine_similarity(group_emb[:, None, :], group_emb[None, :, :], dim=-1)  # [G, G]
            cos.masked_fill_(torch.eye(n, device=cos.device, dtype=torch.bool), 0.0)
            diversity = float(1.0 - cos.sum().item() / (n * (n - 1)))
            for i in indices:
                scores[i] = diversity

        return scores
