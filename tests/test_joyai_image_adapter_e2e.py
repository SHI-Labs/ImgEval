from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
from diffusers.pipelines.joyimage.pipeline_joyimage_edit import JoyImageEditPipeline
from diffusers.pipelines.joyimage.pipeline_joyimage_edit_plus import JoyImageEditPlusPipeline
from PIL import Image

from img_eval.config import load_launch_config
from img_eval.inference.base import Instance
from img_eval.models.joyai_image import JoyAIImageModel
from img_eval.runtime_types import ConditioningImage
from tests.golden_support import REPO_ROOT


class _RecordingPipeline:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        prompts = kwargs["prompt"] if isinstance(kwargs["prompt"], list) else [kwargs["prompt"]]
        return SimpleNamespace(images=[Image.new("RGB", (4, 4), "white") for _ in prompts])


def _make_model(plus: bool) -> JoyAIImageModel:
    pipeline_cls = JoyImageEditPlusPipeline if plus else JoyImageEditPipeline
    model = JoyAIImageModel.__new__(JoyAIImageModel)
    model.device = "cpu"  # set by __init__ (_setup_distributed)
    model.pipeline = _RecordingPipeline()
    model._is_plus = plus
    model._pipeline_call_params = set(inspect.signature(pipeline_cls.__call__).parameters)
    model.width = 1024
    model.height = 1024
    model.num_inference_steps = 40
    model.guidance_scale = 4.0
    model.negative_prompt = None
    model.diffusers_kwargs = {}
    return model


def _request(idx: int, num_references: int = 0) -> Instance:
    references = tuple(
        ConditioningImage(role="source", image=Image.new("RGB", (8, 8), "gray")) for _ in range(num_references)
    )
    return Instance(
        arguments=(f"prompt-{idx}", f"/tmp/out-{idx}.png", f"id-{idx}", 0, "default"),
        conditioning_images=references,
    )


def test_joyai_image_edit_t2i_runs_one_prompt_per_call() -> None:
    model = _make_model(plus=False)
    images = model.generate([_request(0), _request(1)])

    assert len(images) == 2
    assert [call["prompt"] for call in model.pipeline.calls] == ["prompt-0", "prompt-1"]
    for call in model.pipeline.calls:
        assert (call["width"], call["height"], call["guidance_scale"]) == (1024, 1024, 4.0)
        assert "image" not in call


def test_joyai_image_edit_plus_t2i_batches_prompts() -> None:
    model = _make_model(plus=True)
    images = model.generate([_request(0), _request(1)])

    assert len(images) == 2
    assert len(model.pipeline.calls) == 1
    call = model.pipeline.calls[0]
    assert call["prompt"] == ["prompt-0", "prompt-1"]
    assert (call["width"], call["height"], call["guidance_scale"]) == (1024, 1024, 4.0)
    assert "images" not in call


def test_joyai_image_edit_passes_single_source_image_per_call() -> None:
    model = _make_model(plus=False)
    images = model.generate([_request(0, num_references=1), _request(1, num_references=1)])

    assert len(images) == 2
    assert len(model.pipeline.calls) == 2
    call = model.pipeline.calls[0]
    assert call["prompt"] == "prompt-0"
    assert isinstance(call["image"], Image.Image)
    assert "width" not in call and "height" not in call


def test_joyai_image_edit_rejects_multiple_references() -> None:
    model = _make_model(plus=False)
    with pytest.raises(ValueError, match="Edit-Plus"):
        model.generate([_request(0, num_references=2)])


def test_joyai_image_edit_plus_passes_reference_list_and_caps_at_five() -> None:
    model = _make_model(plus=True)
    model.generate([_request(0, num_references=3)])

    call = model.pipeline.calls[0]
    assert len(call["images"]) == 3
    assert "image" not in call
    with pytest.raises(ValueError, match="1-5 reference images"):
        model.generate([_request(1, num_references=6)])


def test_joyai_image_launch_config_resolves_adapter() -> None:
    launch_cfg = load_launch_config(REPO_ROOT / "configs" / "models" / "joyai_image.yaml")
    inference_cfg = launch_cfg.runs[0]

    assert inference_cfg.model_name == "joyai_image"
    assert inference_cfg.model_path == "jdopensource/JoyAI-Image-Edit-Diffusers"
    assert inference_cfg.adapter_kwargs["guidance_scale"] == 4.0
