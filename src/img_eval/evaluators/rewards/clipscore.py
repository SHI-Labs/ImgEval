"""CLIPScore reward model: the cosine similarity between the CLIP embeddings of an image and of its prompt."""

from __future__ import annotations

from typing import TYPE_CHECKING

import open_clip
import torch
from PIL import Image

from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model

if TYPE_CHECKING:
    from img_eval.config import RewardConfig
    from img_eval.evaluators.backends.base import BaseBackend

_HF_CLIP_VIT_L14 = "openai/clip-vit-large-patch14"
_HF_CLIP_VIT_L14_URL = "https://huggingface.co/openai/clip-vit-large-patch14"


@register_reward_model("clipscore", supported_inference_backends=("accelerate",))
class CLIPScoreRewardModel(BaseRewardModel):
    """Prompt-image alignment as the cosine similarity of the CLIP image and text embeddings (ViT-L/14 by default).

    The score is the raw cosine, between -1 and 1; it is not rescaled to 2.5 * max(cosine, 0), the CLIPScore of
    Hessel et al.
    """

    def __init__(
        self,
        device: str = "auto",
        batch_size: int = 8,
        model_name: str = _HF_CLIP_VIT_L14,
        pretrained: str = "openai",
    ) -> None:
        self.device = self._resolve_device(device)
        self.batch_size = max(1, int(batch_size))
        self.model_name = str(model_name).strip()
        self.pretrained = str(pretrained).strip()

        resolved_model_name = self.model_name
        resolved_pretrained = self.pretrained
        if self.model_name in {_HF_CLIP_VIT_L14, _HF_CLIP_VIT_L14_URL}:
            resolved_model_name = "ViT-L-14"
            if not resolved_pretrained:
                resolved_pretrained = "openai"

        # OpenAI CLIP weights expect QuickGELU; other pretrained weights, such as LAION, use GELU.
        model, _, preprocess = open_clip.create_model_and_transforms(
            resolved_model_name,
            pretrained=resolved_pretrained,
            device=self.device,
            force_quick_gelu=resolved_pretrained == "openai",
        )
        # open_clip returns models in training mode, in which BatchNorm (the ResNet CLIPs) depends on the batch.
        self._model = model.eval()
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(resolved_model_name)

    @classmethod
    def from_config(cls, cfg: RewardConfig, backend: BaseBackend) -> CLIPScoreRewardModel:
        kwargs = cfg.backend_kwargs
        return cls(
            device=str(kwargs.get("device", cfg.device)),
            batch_size=int(kwargs.get("batch_size", cfg.batch_size)),
            model_name=str(kwargs.get("model_name", _HF_CLIP_VIT_L14)),
            pretrained=str(kwargs.get("pretrained", "openai")),
        )

    def score(self, prompts: list[str], images: list[Image.Image]) -> list[float]:
        scores = []
        with torch.no_grad():
            for start_idx in range(0, len(prompts), self.batch_size):
                end_idx = start_idx + self.batch_size
                chunk_prompts = prompts[start_idx:end_idx]
                chunk_images = [image.convert("RGB") for image in images[start_idx:end_idx]]

                image_tensors = [self._preprocess(image) for image in chunk_images]
                image_tensor = torch.stack(image_tensors, dim=0).to(self.device)
                text_tensor = self._tokenizer(chunk_prompts).to(self.device)

                image_features = self._model.encode_image(image_tensor)
                text_features = self._model.encode_text(text_tensor)

                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                chunk_scores = (image_features * text_features).sum(dim=-1)
                scores.extend(float(value) for value in chunk_scores.detach().cpu().tolist())
        return scores
