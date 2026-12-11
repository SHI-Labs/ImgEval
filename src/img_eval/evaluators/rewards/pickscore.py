"""PickScore reward model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model

if TYPE_CHECKING:
    from img_eval.config import RewardConfig
    from img_eval.evaluators.backends.base import BaseBackend

_PICKSCORE_PROCESSOR_PATH = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
_PICKSCORE_MODEL_PATH = "yuvalkirstain/PickScore_v1"


@register_reward_model("pickscore", supported_inference_backends=("accelerate",))
class PickScoreRewardModel(BaseRewardModel):
    """Prompt-image alignment scorer powered by PickScore.

    The score is the official PickScore of the model card: ``logit_scale.exp() * cosine(text, image)`` with
    L2-normalised CLIP-H embeddings, typically between 17 and 24. Higher is better.
    """

    def __init__(self, device: str = "auto", dtype: str = "float32", batch_size: int = 8) -> None:
        self.device = self._resolve_device(device)
        self.dtype = str(dtype).strip()
        self.batch_size = max(1, int(batch_size))
        self._torch_dtype = self._DTYPE_MAP.get(self.dtype)
        self._processor = AutoProcessor.from_pretrained(_PICKSCORE_PROCESSOR_PATH)

        model = AutoModel.from_pretrained(_PICKSCORE_MODEL_PATH).eval().to(self.device)
        if self._torch_dtype is not None:
            model = model.to(dtype=self._torch_dtype)
        self._model = model

    @classmethod
    def from_config(cls, cfg: RewardConfig, backend: BaseBackend) -> PickScoreRewardModel:
        kwargs = cfg.backend_kwargs
        return cls(
            device=str(kwargs.get("device", cfg.device)),
            dtype=str(kwargs.get("dtype", cfg.dtype)),
            batch_size=int(kwargs.get("batch_size", cfg.batch_size)),
        )

    def score(self, prompts: list[str], images: list[Image.Image]) -> list[float]:
        scores = []
        with torch.no_grad():
            for start_idx in range(0, len(prompts), self.batch_size):
                end_idx = start_idx + self.batch_size
                chunk_prompts = prompts[start_idx:end_idx]
                chunk_images = [image.convert("RGB") for image in images[start_idx:end_idx]]

                image_inputs = self._processor(
                    images=chunk_images,
                    padding=True,
                    truncation=True,
                    max_length=77,
                    return_tensors="pt",
                )
                image_inputs = {key: value.to(device=self.device) for key, value in image_inputs.items()}

                text_inputs = self._processor(
                    text=chunk_prompts,
                    padding=True,
                    truncation=True,
                    max_length=77,
                    return_tensors="pt",
                )
                text_inputs = {key: value.to(device=self.device) for key, value in text_inputs.items()}

                image_embs = self._model.get_image_features(**image_inputs)
                if not torch.is_tensor(image_embs):
                    image_embs = image_embs.pooler_output if hasattr(image_embs, "pooler_output") else image_embs[0]
                image_embs = image_embs / image_embs.norm(p=2, dim=-1, keepdim=True)

                text_embs = self._model.get_text_features(**text_inputs)
                if not torch.is_tensor(text_embs):
                    text_embs = text_embs.pooler_output if hasattr(text_embs, "pooler_output") else text_embs[0]
                text_embs = text_embs / text_embs.norm(p=2, dim=-1, keepdim=True)

                chunk_scores = (self._model.logit_scale.exp() * (text_embs @ image_embs.T)).diag()
                scores.extend(float(value) for value in chunk_scores.detach().cpu().tolist())

        return scores
