from __future__ import annotations

import inspect
from types import SimpleNamespace

from diffusers.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import QwenImage21Pipeline
from PIL import Image

from img_eval.config import load_launch_config
from img_eval.inference.base import Instance
from img_eval.models.qwen_image import QwenImageModel, _qwen_image_pipeline_cls
from img_eval.runtime_types import ConditioningImage
from tests.golden_support import REPO_ROOT


def _rgba_with_transparent_corner() -> Image.Image:
    image = Image.new("RGBA", (4, 4), (10, 20, 30, 255))
    image.putpixel((0, 0), (0, 0, 0, 0))
    return image


class _RecordingPipeline:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        prompts = kwargs["prompt"] if isinstance(kwargs["prompt"], list) else [kwargs["prompt"]]
        return SimpleNamespace(images=[_rgba_with_transparent_corner() for _ in prompts])


def _make_model(keep_alpha: bool = False) -> QwenImageModel:
    model = QwenImageModel.__new__(QwenImageModel)
    model.device = "cpu"  # set by __init__ (_setup_distributed)
    model.pipeline = _RecordingPipeline()
    model._pipeline_cls = QwenImage21Pipeline
    model._is_edit = False
    model._pipeline_call_params = set(inspect.signature(QwenImage21Pipeline.__call__).parameters)
    model.width = 1024
    model.height = 1024
    model.num_inference_steps = 40
    model.guidance_scale = 4.0
    model.true_cfg_scale = None
    model.negative_prompt = None
    model.keep_alpha = keep_alpha
    model.diffusers_kwargs = {}
    return model


def _request(idx: int, *references: Image.Image) -> Instance:
    return Instance(
        arguments=(f"prompt-{idx}", f"/tmp/out-{idx}.png", f"id-{idx}", 0, "default"),
        conditioning_images=tuple(ConditioningImage(role="source", image=ref) for ref in references),
    )


def test_qwen_image_21_model_paths_route_to_unified_pipeline() -> None:
    assert _qwen_image_pipeline_cls("Qwen/Qwen-Image-2.1") is QwenImage21Pipeline
    assert _qwen_image_pipeline_cls("Qwen/Qwen-Image-2.1-Turbo") is QwenImage21Pipeline
    assert _qwen_image_pipeline_cls("Qwen/Qwen-Image-2512") is QwenImagePipeline
    assert _qwen_image_pipeline_cls("Qwen/Qwen-Image-Edit-2511") is QwenImageEditPlusPipeline


def test_qwen_image_21_t2i_batches_prompts_and_flattens_alpha_onto_white() -> None:
    model = _make_model()
    images = model.generate([_request(0), _request(1)])

    assert len(model.pipeline.calls) == 1
    call = model.pipeline.calls[0]
    assert call["prompt"] == ["prompt-0", "prompt-1"]
    assert (call["width"], call["height"], call["num_inference_steps"]) == (1024, 1024, 40)
    assert call["num_images_per_prompt"] == 1
    assert "guidance_scale" not in call  # Qwen-Image 2.1 only exposes true_cfg_scale
    assert [image.mode for image in images] == ["RGB", "RGB"]
    assert images[0].getpixel((0, 0)) == (255, 255, 255)
    assert images[0].getpixel((1, 1)) == (10, 20, 30)


def test_qwen_image_21_edit_runs_one_call_per_request_with_every_reference() -> None:
    model = _make_model()
    first, second, third = (Image.new("RGB", (8, 8), color) for color in ("red", "green", "blue"))
    images = model.generate([_request(0, first, second), _request(1, third)])

    assert len(images) == 2
    assert len(model.pipeline.calls) == 2
    first_call, second_call = model.pipeline.calls
    assert first_call["prompt"] == "prompt-0"
    assert [ref.getpixel((0, 0)) for ref in first_call["image"]] == [(255, 0, 0), (0, 128, 0)]
    assert len(second_call["image"]) == 1
    assert "width" not in first_call and "height" not in first_call  # output follows the last reference's aspect


def test_qwen_image_21_edit_keeps_reference_transparency() -> None:
    model = _make_model()
    model.generate([_request(0, _rgba_with_transparent_corner(), Image.new("L", (8, 8)))])

    transparent, grayscale = model.pipeline.calls[0]["image"]
    assert transparent.mode == "RGBA" and transparent.getpixel((0, 0)) == (0, 0, 0, 0)
    assert grayscale.mode == "RGB"


def test_qwen_image_21_t2i_repeats_negative_prompt_for_each_prompt() -> None:
    model = _make_model()
    model.negative_prompt = "blurry"
    model.true_cfg_scale = 4.0
    model.generate([_request(0), _request(1), _request(2)])

    call = model.pipeline.calls[0]
    assert call["negative_prompt"] == ["blurry", "blurry", "blurry"]
    assert call["true_cfg_scale"] == 4.0


def test_qwen_image_21_keep_alpha_returns_rgba_outputs() -> None:
    model = _make_model(keep_alpha=True)
    images = model.generate([_request(0)])

    assert images[0].mode == "RGBA"
    assert images[0].getpixel((0, 0)) == (0, 0, 0, 0)


def test_qwen_image_21_launch_config_resolves_qwen_image_adapter() -> None:
    launch_cfg = load_launch_config(REPO_ROOT / "configs" / "models" / "qwen_image_2_1.yaml")
    inference_cfg = launch_cfg.runs[0]

    assert inference_cfg.model_name == "qwen_image"
    assert inference_cfg.model_path == "Qwen/Qwen-Image-2.1"
    assert inference_cfg.adapter_kwargs["num_inference_steps"] == 40
    assert "true_cfg_scale" not in inference_cfg.adapter_kwargs


def test_qwen_image_edit_plus_runs_one_call_per_edit_with_its_own_references() -> None:
    """Runs image edits individually so each edit request receives only its own reference images."""
    model = _make_model()
    model._pipeline_cls = QwenImageEditPlusPipeline
    model._is_edit = True
    model._pipeline_call_params = set(inspect.signature(QwenImageEditPlusPipeline.__call__).parameters)
    first, second, third = (Image.new("RGB", (8, 8), color) for color in ("red", "green", "blue"))
    images = model.generate([_request(0, first), _request(1, second, third)])

    assert len(images) == 2
    first_call, second_call = model.pipeline.calls
    assert first_call["prompt"] == "prompt-0"
    assert [ref.getpixel((0, 0)) for ref in first_call["image"]] == [(255, 0, 0)]
    assert [ref.getpixel((0, 0)) for ref in second_call["image"]] == [(0, 128, 0), (0, 0, 255)]
