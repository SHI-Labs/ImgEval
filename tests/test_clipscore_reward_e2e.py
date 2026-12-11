"""CLIPScore runs OpenAI's CLIP weights with the QuickGELU activation they were trained with, in eval mode.

open_clip's ViT-L-14 defaults to GELU; loading pretrained="openai" requires force_quick_gelu to match
the reference openai/clip-vit-large-patch14 model embeddings and scores. open_clip also returns its models in
training mode, in which a model with BatchNorm scores an image differently depending on the rest of its batch.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from PIL import Image

from img_eval.evaluators.rewards import clipscore


@pytest.mark.parametrize(("pretrained", "quick_gelu"), [("openai", True), ("laion2b_s32b_b82k", False)])
def test_openai_weights_run_with_quick_gelu(
    monkeypatch: pytest.MonkeyPatch, pretrained: str, quick_gelu: bool
) -> None:
    calls: list[dict[str, Any]] = []

    def _create(name: str, **kwargs: Any) -> tuple[Any, Any, Any]:
        calls.append({"name": name, **kwargs})
        return torch.nn.Identity(), None, object()

    monkeypatch.setattr(clipscore.open_clip, "create_model_and_transforms", _create)
    monkeypatch.setattr(clipscore.open_clip, "get_tokenizer", lambda name: object())
    clipscore.CLIPScoreRewardModel(device="cpu", pretrained=pretrained)
    assert calls[0]["name"] == "ViT-L-14" and calls[0]["pretrained"] == pretrained
    assert calls[0].get("force_quick_gelu", False) is quick_gelu


def test_clip_scores_in_eval_mode() -> None:
    """A ResNet CLIP (BatchNorm), chosen through `backend_kwargs.model_name`, gives an image the same score alone and
    in a batch. Random weights: no download."""
    torch.manual_seed(0)
    model = clipscore.CLIPScoreRewardModel(device="cpu", batch_size=4, model_name="RN50", pretrained="")
    assert not model._model.training

    images = []
    for index in range(4):
        image = Image.new("RGB", (48, 40))
        image.putdata([((x * 7 + index * 53) % 256, (y * 5) % 256, (x + y) * (index + 1) % 256)
                       for y in range(40) for x in range(48)])
        images.append(image)
    prompts = ["a cat", "a dog on a bench", "three red apples", "x"]
    in_a_batch = model.score(prompts, images)
    model.batch_size = 1
    alone = model.score(prompts, images)
    assert in_a_batch == pytest.approx(alone, abs=1e-5)
