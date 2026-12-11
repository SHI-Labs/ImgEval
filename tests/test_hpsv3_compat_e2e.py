"""HPSv3 runs on transformers 5 / trl 1 through img_eval's shims (CI has no hpsv3: its classes are stood in for)."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from img_eval.evaluators.rewards import hpsv3 as hpsv3_reward


class _Visual(torch.nn.Module):
    """transformers 5's vision tower: no get_dtype(), and it returns a ModelOutput instead of the embeddings."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(2, 2)

    def forward(self, pixel_values: torch.Tensor, grid_thw: object = None) -> SimpleNamespace:
        return SimpleNamespace(pooler_output=pixel_values * 2)


class _RewardModel(torch.nn.Module):
    """hpsv3's Qwen2VLRewardModelBT as written for transformers 4: self.visual, visual.get_dtype(), a tensor back."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(use_cache=True, text_config=SimpleNamespace(use_cache=True))
        self.model = torch.nn.Module()
        self.model.visual = _Visual()

    @classmethod
    def from_pretrained(cls, path: str, **kwargs: object) -> _RewardModel:
        assert "use_cache" not in kwargs, "transformers 5 passes it on to __init__, which rejects it"
        return cls()

    def forward(self, input_ids: object = None, pixel_values: torch.Tensor | None = None,
                return_dict: bool | None = None) -> dict[str, object]:
        dtype = self.visual.get_dtype()
        embeds = self.visual(pixel_values, grid_thw=None)
        return {"embeds": embeds.to(dtype)}


def test_hpsv3_loads_and_scores_through_the_shims(monkeypatch: pytest.MonkeyPatch) -> None:
    """HPSv3 loads and scores under transformers 5.x and trl 1.x using compatibility shims for removed symbols,
    forward call arguments, and visual tower attributes."""
    trl = types.ModuleType("trl")
    trl_utils = types.ModuleType("trl.trainer.utils")
    trl_utils.get_quantization_config = lambda model_args: None
    trainer = types.ModuleType("hpsv3.model.qwen2vl_trainer")
    trainer.Qwen2VLRewardModelBT = _RewardModel
    for name, module in {"trl": trl, "trl.trainer": types.ModuleType("trl.trainer"), "trl.trainer.utils": trl_utils,
                         "hpsv3": types.ModuleType("hpsv3"), "hpsv3.model": types.ModuleType("hpsv3.model"),
                         "hpsv3.model.qwen2vl_trainer": trainer}.items():
        monkeypatch.setitem(sys.modules, name, module)

    hpsv3_reward.ensure_hpsv3_import_compatibility()

    assert trl.get_quantization_config is trl_utils.get_quantization_config and callable(trl.get_kbit_device_map)
    model = _RewardModel.from_pretrained("MizzenAI/HPSv3", use_cache=False)
    assert model.config.use_cache is False and model.config.text_config.use_cache is False
    out = model(input_ids=None, pixel_values=torch.ones(2, 2), mm_token_type_ids=torch.zeros(2), return_dict=True)
    assert torch.equal(out["embeds"], torch.full((2, 2), 2.0))
    assert "forward" not in model.model.visual.__dict__ and "get_dtype" not in model.model.visual.__dict__


def test_qwen2_vl_config_reads_text_fields_from_text_config() -> None:
    """hpsv3's reward head reads config.hidden_size, which transformers 5 keeps in Qwen2VLConfig.text_config."""
    from transformers import Qwen2VLConfig

    from img_eval.models._transformers5_compat import _install_qwen25vl_text_config_aliases

    _install_qwen25vl_text_config_aliases()
    config = Qwen2VLConfig()
    assert config.hidden_size == config.text_config.hidden_size
