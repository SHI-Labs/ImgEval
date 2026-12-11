from __future__ import annotations

from types import SimpleNamespace

from PIL import Image

from img_eval.inference.base import Instance
from img_eval.models.longcat_image import LongCatImageModel


class _RecordingPipeline:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(images=[Image.new("RGB", (4, 4), color="white")])


def _make_t2i_model() -> LongCatImageModel:
    model = LongCatImageModel.__new__(LongCatImageModel)
    model.device = "cpu"  # set by __init__ (_setup_distributed)
    model.pipeline = _RecordingPipeline()
    model._pipeline_call_params = {
        "prompt", "width", "height", "num_inference_steps",
        "guidance_scale", "negative_prompt", "num_images_per_prompt",
        "enable_cfg_renorm", "enable_prompt_rewrite",
    }
    model._is_edit = False
    model.width = 1024
    model.height = 1024
    model.num_inference_steps = 50
    model.guidance_scale = 4.0
    model.negative_prompt = None
    model.diffusers_kwargs = {"enable_cfg_renorm": True, "enable_prompt_rewrite": True}
    return model


def test_longcat_adapter_generates_single_request() -> None:
    model = _make_t2i_model()
    request = Instance(arguments=("prompt-0", "/tmp/out-0.png", "id-0", 0, "default"))
    images = model.generate([request])

    assert len(images) == 1
    assert len(model.pipeline.calls) == 1
    assert model.pipeline.calls[0]["prompt"] == "prompt-0"
    assert model.pipeline.calls[0]["num_images_per_prompt"] == 1
    assert model.pipeline.calls[0]["enable_cfg_renorm"] is True
    assert model.pipeline.calls[0]["enable_prompt_rewrite"] is True


def test_longcat_adapter_rejects_batch_size_greater_than_one() -> None:
    model = _make_t2i_model()
    requests = [
        Instance(arguments=(f"prompt-{idx}", f"/tmp/out-{idx}.png", f"id-{idx}", 0, "default")) for idx in range(2)
    ]
    try:
        model.generate(requests)
    except ValueError as exc:
        assert "batch_size=1" in str(exc)
    else:
        raise AssertionError("Expected longcat_image to reject batch_size > 1")


def test_longcat_t2i_rejects_conditioning_images() -> None:
    model = _make_t2i_model()
    from img_eval.runtime_types import ConditioningImage
    request = Instance(
        arguments=("edit prompt", "/tmp/out.png", "id-0", 0, "default"),
        conditioning_images=(ConditioningImage(role="source", image="test.png"),),
    )
    try:
        model.generate([request])
    except ValueError as exc:
        assert "does not support image editing" in str(exc)
    else:
        raise AssertionError("Expected T2I model to reject conditioning images")


def test_longcat_edit_rejects_no_conditioning_images() -> None:
    model = _make_t2i_model()
    model._is_edit = True
    request = Instance(arguments=("prompt", "/tmp/out.png", "id-0", 0, "default"))
    try:
        model.generate([request])
    except ValueError as exc:
        assert "requires a conditioning image" in str(exc)
    else:
        raise AssertionError("Expected edit model to reject request without conditioning image")


def test_longcat_adapter_rejects_multi_image_response_for_single_request() -> None:
    class _BadPipeline:
        def __call__(self, **kwargs):
            return SimpleNamespace(images=[Image.new("RGB", (1, 1)), Image.new("RGB", (1, 1))])

    model = _make_t2i_model()
    model.pipeline = _BadPipeline()
    model._pipeline_call_params = {"prompt", "num_images_per_prompt"}

    request = Instance(arguments=("prompt", "/tmp/out.png", "id-0", 0, "default"))
    try:
        model.generate([request])
    except RuntimeError as exc:
        assert "returned 2 images for 1 prompt" in str(exc)
    else:
        raise AssertionError("Expected LongCat adapter to reject multi-image single-request response")
