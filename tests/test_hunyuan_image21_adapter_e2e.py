from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
from diffusers.guiders import AdaptiveProjectedMixGuidance
from diffusers.pipelines.hunyuan_image.pipeline_hunyuanimage import HunyuanImagePipeline
from PIL import Image

from img_eval.config import load_launch_config
from img_eval.inference.base import Instance
from img_eval.models import hunyuan as hunyuan_module
from img_eval.models.hunyuan import HunyuanModel, _hunyuan_variant
from img_eval.runtime_types import ConditioningImage
from tests.golden_support import REPO_ROOT

BASE_REPO = "hunyuanvideo-community/HunyuanImage-2.1-Diffusers"
DISTILLED_REPO = "hunyuanvideo-community/HunyuanImage-2.1-Distilled-Diffusers"


class _FakeHunyuanImagePipeline:
    """Stands in for HunyuanImagePipeline: real `__call__` signature, real guider objects, no weights."""

    loaded: dict[str, object] = {}

    def __init__(self, distilled: bool) -> None:
        self.transformer = SimpleNamespace(config=SimpleNamespace(guidance_embeds=distilled))
        self.guider = None if distilled else AdaptiveProjectedMixGuidance(guidance_scale=3.5)
        self.ocr_guider = None if distilled else AdaptiveProjectedMixGuidance(guidance_scale=3.5)
        self.calls: list[dict[str, object]] = []

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        cls.loaded = {"path": path, **kwargs}
        return cls(distilled="distilled" in path.lower())

    def __call__(self, **kwargs):
        inspect.signature(HunyuanImagePipeline.__call__).bind(self, **kwargs)
        self.calls.append(kwargs)
        return SimpleNamespace(images=[Image.new("RGB", (4, 4), "white") for _ in kwargs["prompt"]])

    def to(self, device):
        return self

    def set_progress_bar_config(self, **kwargs) -> None:
        pass


_FakeHunyuanImagePipeline.__call__.__signature__ = inspect.signature(HunyuanImagePipeline.__call__)


@pytest.fixture
def make_model(monkeypatch):
    def _fake_setup_distributed(self, device="auto"):
        self.device = "cpu"
        return SimpleNamespace(num_processes=1)

    monkeypatch.setattr(hunyuan_module, "HunyuanImagePipeline", _FakeHunyuanImagePipeline)
    monkeypatch.setattr(HunyuanModel, "_setup_distributed", _fake_setup_distributed)

    def _make(model_path: str, **kwargs) -> HunyuanModel:
        return HunyuanModel(model_name="hunyuan", model_path=model_path, **kwargs)

    return _make


def _requests(count: int, with_reference: bool = False) -> list[Instance]:
    references = (ConditioningImage(role="source", image=Image.new("RGB", (8, 8))),) if with_reference else ()
    return [
        Instance(
            arguments=(f"prompt-{i}", f"/tmp/out-{i}.png", f"id-{i}", 0, "default"),
            conditioning_images=references,
        )
        for i in range(count)
    ]


def test_hunyuan_model_paths_route_to_variants() -> None:
    assert _hunyuan_variant(BASE_REPO) == "image21"
    assert _hunyuan_variant(DISTILLED_REPO) == "image21"
    assert _hunyuan_variant("Tencent-Hunyuan/HunyuanDiT-Diffusers") == "dit"
    for unsupported in ("tencent/HunyuanImage-3.0", "tencent/HunyuanImage-3.0-Instruct"):
        with pytest.raises(ValueError, match="HunyuanDiT and HunyuanImage-2.1"):
            _hunyuan_variant(unsupported)


def test_hunyuan_image21_base_sets_guidance_on_both_guiders(make_model) -> None:
    model = make_model(BASE_REPO, guidance_scale=5.0, num_inference_steps=50, width=2048, height=2048)

    assert _FakeHunyuanImagePipeline.loaded["dtype"] is torch.bfloat16
    assert model.pipeline.guider.guidance_scale == 5.0
    assert model.pipeline.ocr_guider.guidance_scale == 5.0
    assert model.pipeline.guider.adaptive_projected_guidance_scale == 10.0  # rest of the guider config is kept

    model.generate(_requests(2))
    (call,) = model.pipeline.calls
    assert call["prompt"] == ["prompt-0", "prompt-1"]
    assert (call["width"], call["height"], call["num_inference_steps"]) == (2048, 2048, 50)
    assert "distilled_guidance_scale" not in call


def test_hunyuan_image21_distilled_passes_distilled_guidance_per_call(make_model) -> None:
    model = make_model(DISTILLED_REPO, guidance_scale=3.25, num_inference_steps=8)
    model.generate(_requests(1))

    (call,) = model.pipeline.calls
    assert call["distilled_guidance_scale"] == 3.25
    assert call["num_inference_steps"] == 8


def test_hunyuan_image21_repeats_negative_prompt_for_each_prompt(make_model) -> None:
    model = make_model(BASE_REPO, negative_prompt="blurry")
    model.generate(_requests(3))

    assert model.pipeline.calls[0]["negative_prompt"] == ["blurry", "blurry", "blurry"]


def test_hunyuan_image21_rejects_editing_and_tencent_checkpoint_layout(make_model) -> None:
    model = make_model(BASE_REPO)
    with pytest.raises(ValueError, match="does not support image editing"):
        model.generate(_requests(1, with_reference=True))
    with pytest.raises(ValueError, match="hunyuanvideo-community/HunyuanImage-2.1-Diffusers"):
        make_model("tencent/HunyuanImage-2.1")


def test_hunyuan_image21_launch_config_resolves_hunyuan_adapter() -> None:
    launch_cfg = load_launch_config(REPO_ROOT / "configs" / "models" / "hunyuan_image_2_1.yaml")
    inference_cfg = launch_cfg.runs[0]

    assert inference_cfg.model_name == "hunyuan"
    assert _hunyuan_variant(inference_cfg.model_path) == "image21"
    assert inference_cfg.adapter_kwargs["width"] == inference_cfg.adapter_kwargs["height"] == 2048
