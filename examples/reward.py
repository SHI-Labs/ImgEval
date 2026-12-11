"""Template for adding a custom reward model.

Steps:
1. Copy this file to ``src/img_eval/evaluators/rewards/<backend_id>.py``.
2. Implement one ``BaseRewardModel`` subclass.
3. The ``@register_reward_model`` decorator auto-discovers the backend.

See ``docs/reward-models.md`` for the full authoring guide.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from PIL import Image

from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model

if TYPE_CHECKING:
    from img_eval.config import RewardConfig
    from img_eval.evaluators.backends.base import BaseBackend


@register_reward_model("your_reward", supported_inference_backends=("accelerate",))
class YourRewardModel(BaseRewardModel):
    """Minimal custom reward model."""

    def __init__(
        self,
        device: str = "auto",
        dtype: str = "float32",
        batch_size: int = 8,
    ) -> None:
        # ``_resolve_device`` handles "auto" → cuda/cpu; ``_DTYPE_MAP`` is provided by BaseRewardModel.
        self.device = self._resolve_device(device)
        self.dtype = str(dtype).strip()
        self.batch_size = max(1, int(batch_size))
        self._torch_dtype = self._DTYPE_MAP.get(self.dtype)
        # Load your scoring model here, e.g.:
        #     self._model = AutoModel.from_pretrained(...).eval().to(self.device)
        #     if self._torch_dtype is not None:
        #         self._model = self._model.to(dtype=self._torch_dtype)

    @classmethod
    def from_config(cls, cfg: RewardConfig, backend: BaseBackend) -> YourRewardModel:
        kwargs = cfg.backend_kwargs
        return cls(
            device=str(kwargs.get("device", cfg.device)),
            dtype=str(kwargs.get("dtype", cfg.dtype)),
            batch_size=int(kwargs.get("batch_size", cfg.batch_size)),
        )

    def score(self, prompts: list[str], images: list[Image.Image]) -> list[float]:
        """Score prompt-image pairs. Return one float per pair."""
        scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(prompts), self.batch_size):
                chunk_prompts = prompts[start : start + self.batch_size]
                chunk_images = [img.convert("RGB") for img in images[start : start + self.batch_size]]
                # Replace this stub with real chunk inference, e.g.:
                #     batch_inputs = self._processor(text=chunk_prompts, images=chunk_images).to(self.device)
                #     batch_scores = self._model(**batch_inputs).logits.squeeze(-1)
                assert len(chunk_prompts) == len(chunk_images)
                scores.extend(0.0 for _ in chunk_prompts)
        return scores
