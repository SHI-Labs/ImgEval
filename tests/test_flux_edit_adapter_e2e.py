from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
from diffusers.pipelines.flux.pipeline_flux_kontext import FluxKontextPipeline
from diffusers.pipelines.flux2.pipeline_flux2 import Flux2Pipeline
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from PIL import Image

from img_eval.inference.base import Instance
from img_eval.models.flux import FluxModel, _flux_pipeline_cls
from img_eval.runtime_types import ConditioningImage


class _RecordingPipeline:
    """Accepts exactly the keyword arguments of the real pipeline's `__call__`."""

    def __init__(self, pipeline_cls: type) -> None:
        self.signature = inspect.signature(pipeline_cls.__call__)
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs):
        self.signature.bind(self, **kwargs)
        self.calls.append(kwargs)
        prompts = kwargs["prompt"] if isinstance(kwargs["prompt"], list) else [kwargs["prompt"]]
        return SimpleNamespace(images=[Image.new("RGB", (4, 4), "white") for _ in prompts])


def _make_model(pipeline_cls: type) -> FluxModel:
    model = FluxModel.__new__(FluxModel)
    model.device = "cpu"  # set by __init__ (_setup_distributed)
    model.pipeline = _RecordingPipeline(pipeline_cls)
    model._pipeline_cls = pipeline_cls
    model._pipeline_call_params = set(inspect.signature(pipeline_cls.__call__).parameters)
    model.width = 1024
    model.height = 1024
    model.num_inference_steps = 4
    model.guidance_scale = 1.0
    model.true_cfg_scale = None
    model.negative_prompt = None
    model.diffusers_kwargs = {}
    return model


def _request(idx: int, *references: Image.Image) -> Instance:
    return Instance(
        arguments=(f"prompt-{idx}", f"/tmp/out-{idx}.png", f"id-{idx}", 0, "default"),
        conditioning_images=tuple(ConditioningImage(role="source", image=ref) for ref in references),
    )


def test_flux_model_paths_route_to_pipelines() -> None:
    assert _flux_pipeline_cls("black-forest-labs/FLUX.2-klein-4B") is Flux2KleinPipeline
    assert _flux_pipeline_cls("black-forest-labs/FLUX.2-dev") is Flux2Pipeline
    assert _flux_pipeline_cls("black-forest-labs/FLUX.1-Kontext-dev") is FluxKontextPipeline


@pytest.mark.parametrize("pipeline_cls", [Flux2KleinPipeline, Flux2Pipeline])
def test_flux2_edit_runs_one_call_per_request_with_every_reference(pipeline_cls: type) -> None:
    model = _make_model(pipeline_cls)
    source, extra, other = (Image.new("RGB", (8, 8), color) for color in ("red", "green", "blue"))
    images = model.generate([_request(0, source, extra), _request(1, other)])

    assert len(images) == 2
    first, second = model.pipeline.calls
    assert first["prompt"] == "prompt-0"
    assert [ref.getpixel((0, 0)) for ref in first["image"]] == [(255, 0, 0), (0, 128, 0)]
    assert [ref.getpixel((0, 0)) for ref in second["image"]] == [(0, 0, 255)]
    assert (first["num_inference_steps"], first["guidance_scale"], first["num_images_per_prompt"]) == (4, 1.0, 1)
    assert "width" not in first and "height" not in first  # output size follows the source image


def test_flux2_edit_rejects_requests_without_reference_in_an_edit_batch() -> None:
    model = _make_model(Flux2KleinPipeline)
    with pytest.raises(ValueError, match="missing conditioning image"):
        model.generate([_request(0, Image.new("RGB", (8, 8))), _request(1)])


def test_flux2_text_to_image_still_batches_prompts() -> None:
    model = _make_model(Flux2KleinPipeline)
    images = model.generate([_request(0), _request(1)])

    assert len(images) == 2
    (call,) = model.pipeline.calls
    assert call["prompt"] == ["prompt-0", "prompt-1"]
    assert (call["width"], call["height"]) == (1024, 1024)
    assert "image" not in call


def test_flux1_kontext_edit_still_batches_source_images() -> None:
    model = _make_model(FluxKontextPipeline)
    images = model.generate([_request(0, Image.new("RGB", (8, 8))), _request(1, Image.new("RGB", (8, 8)))])

    assert len(images) == 2
    (call,) = model.pipeline.calls
    assert call["prompt"] == ["prompt-0", "prompt-1"]
    assert len(call["image"]) == 2
