"""PickScore reports the model card's value: logit scale x cosine similarity, without rescaling."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from PIL import Image

from img_eval.evaluators.rewards import pickscore


class _Processor:
    def __call__(self, images: Any = None, text: Any = None, **_: Any) -> dict[str, torch.Tensor]:
        count = len(images if images is not None else text)
        return {"x": torch.zeros(count, 1)}


class _Model(torch.nn.Module):
    """CLIP stand-in: every text embeds to (1, 0), image k to an angle whose cosine is ``cosines[k]``."""

    def __init__(self, cosines: list[float]) -> None:
        super().__init__()
        self.logit_scale = torch.nn.Parameter(torch.tensor(math.log(100.0)))
        self._cosines = cosines
        self._seen = 0

    def get_text_features(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tensor([[3.0, 0.0]]).repeat(x.shape[0], 1)  # not unit length: the backend normalises

    def get_image_features(self, x: torch.Tensor) -> torch.Tensor:
        chunk = self._cosines[self._seen : self._seen + x.shape[0]]
        self._seen += x.shape[0]
        return torch.tensor([[2.0 * c, 2.0 * math.sqrt(1.0 - c * c)] for c in chunk])


def test_pickscore_is_logit_scale_times_cosine(monkeypatch: pytest.MonkeyPatch) -> None:
    cosines = [0.22, 0.18, 0.25]
    model = _Model(cosines)
    monkeypatch.setattr(pickscore.AutoProcessor, "from_pretrained", lambda *_a, **_k: _Processor())
    monkeypatch.setattr(pickscore.AutoModel, "from_pretrained", lambda *_a, **_k: model)

    reward = pickscore.PickScoreRewardModel(device="cpu", batch_size=2)
    images = [Image.new("RGB", (8, 8)) for _ in cosines]
    scores = reward.score(["a", "b", "c"], images)

    assert scores == pytest.approx([22.0, 18.0, 25.0], abs=1e-4)
