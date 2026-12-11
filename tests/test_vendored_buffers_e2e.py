"""Vendored model code keeps buffers computed in ``__init__`` under transformers 5.x meta-device initialization.

Ensures rotary embedding frequency buffers in vendored vision encoders are properly initialized rather than
retaining uninitialized or NaN memory.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest
import torch

_VENDORED_MODEL = '''
import torch
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel


class Qwen3VLVisionRotaryEmbedding(nn.Module):  # as in HiDream-O1-Image models/qwen3_vl_transformers.py
    inv_freq: torch.Tensor

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)


class Qwen3VLTextRotaryEmbedding(nn.Module):
    def __init__(self, config, device=None):
        super().__init__()


class Qwen3VLConfig(PretrainedConfig):
    model_type = "img_eval_test_hidream_o1"


class _Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(16)
        self.proj = nn.Linear(4, 4)


class Qwen3VLForConditionalGeneration(PreTrainedModel):
    config_class = Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.visual = _Vision()
        self.post_init()
'''


@pytest.fixture
def vendored_o1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    repo = tmp_path / "HiDream-O1-Image"
    (repo / "models").mkdir(parents=True)
    (repo / "models" / "__init__.py").write_text("")
    (repo / "models" / "qwen3_vl_transformers.py").write_text(textwrap.dedent(_VENDORED_MODEL))
    (repo / "models" / "pipeline.py").write_text("DEFAULT_TIMESTEPS = [999]\n\ndef generate_image(*args, **kwargs):\n"
                                                 "    raise AssertionError('not called')\n")
    monkeypatch.syspath_prepend(str(repo))
    for name in [name for name in sys.modules if name == "models" or name.startswith("models.")]:
        monkeypatch.delitem(sys.modules, name)
    from models.qwen3_vl_transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration  # type: ignore

    checkpoint = tmp_path / "HiDream-O1-Image-checkpoint"
    Qwen3VLForConditionalGeneration(Qwen3VLConfig()).save_pretrained(checkpoint)
    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda *args, **kwargs: object())
    yield repo, checkpoint
    for name in [name for name in sys.modules if name == "models" or name.startswith("models.")]:
        sys.modules.pop(name, None)


def test_hidream_o1_vision_rotary_frequencies_are_computed_not_left_uninitialized(
    vendored_o1: tuple[Path, Path],
) -> None:
    from img_eval.config import RunConfig
    from img_eval.inference.factory import build_t2i_model

    repo, checkpoint = vendored_o1
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        adapter = build_t2i_model(RunConfig(
            model_name="hidream", model_path=str(checkpoint), benchmark="b",
            adapter_kwargs={"device": "cpu", "repo_path": str(repo)},
        ))
    finally:
        torch.use_deterministic_algorithms(False)
    inv_freq = adapter._o1_model.visual.rotary_pos_emb.inv_freq
    assert torch.equal(inv_freq, 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float) / 16)))
    assert adapter._o1_model.visual.proj.weight.isfinite().all(), "weights come from the checkpoint"


_VENDORED_MING_VIT = '''
import torch
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel


class Qwen2_5_VisionRotaryEmbedding(nn.Module):  # as in Ming-Lite-Uni Ming_Uni/qwen2_5_vit.py
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)


class VisionConfig(PretrainedConfig):
    model_type = "img_eval_test_ming_vit"


class Qwen2_5_VisionTransformer(PreTrainedModel):
    config_class = VisionConfig

    def __init__(self, config):
        super().__init__(config)
        self.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(20)
        self.proj = nn.Linear(4, 4)
        self.post_init()
'''

_VENDORED_MING_INFERENCE = '''
import os

from torch import nn

from Ming_Uni.qwen2_5_vit import Qwen2_5_VisionTransformer


class Ming_Uni_Inference(nn.Module):
    def __init__(self, inference_model_path):
        super().__init__()
        self.eva_encoder = Qwen2_5_VisionTransformer.from_pretrained(os.path.join(inference_model_path, "eva"))
'''


def test_ming_lite_image_encoder_rotary_frequencies_are_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ming-Lite-Uni image encoder rotary frequency buffers are computed during model initialization."""
    from img_eval.models import ming_lite

    repo = tmp_path / "Ming-Lite-Uni"
    (repo / "Ming_Uni").mkdir(parents=True)
    (repo / "Ming_Uni" / "__init__.py").write_text("")
    (repo / "Ming_Uni" / "qwen2_5_vit.py").write_text(textwrap.dedent(_VENDORED_MING_VIT))
    (repo / "Ming_Uni" / "MingUniInference.py").write_text(textwrap.dedent(_VENDORED_MING_INFERENCE))
    (repo / "Ming_Uni" / "process.py").write_text("class MyProcessor:\n    def __init__(self, path):\n        pass\n")
    monkeypatch.syspath_prepend(str(repo))
    for name in [name for name in sys.modules if name == "Ming_Uni" or name.startswith("Ming_Uni.")]:
        monkeypatch.delitem(sys.modules, name)
    from Ming_Uni.qwen2_5_vit import Qwen2_5_VisionTransformer, VisionConfig  # type: ignore

    Qwen2_5_VisionTransformer(VisionConfig()).save_pretrained(repo / "eva")
    monkeypatch.setattr(ming_lite, "_patch_ming_lite_runtime", lambda: None)  # patches the real repo's other modules
    try:
        adapter = ming_lite.MingLiteModel("ming_lite", "inclusionAI/Ming-Lite-Uni", repo_path=str(repo), device="cpu")
        assert not torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(False)
        for name in [name for name in sys.modules if name == "Ming_Uni" or name.startswith("Ming_Uni.")]:
            sys.modules.pop(name, None)
    expected = 1.0 / (10000.0 ** (torch.arange(0, 20, 2, dtype=torch.float) / 20))
    assert torch.equal(adapter._model.eva_encoder.rotary_pos_emb.inv_freq, expected.to(torch.bfloat16))
