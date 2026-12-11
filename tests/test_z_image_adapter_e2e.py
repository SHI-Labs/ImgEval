"""z_image batches prompts with the shipped settings: Z-Image pipelines need one negative prompt per prompt."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import pytest
from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline
from diffusers.pipelines.z_image.pipeline_z_image_img2img import ZImageImg2ImgPipeline
from PIL import Image

from img_eval.config import load_launch_config
from img_eval.inference.base import Instance
from img_eval.models.z_image import ZImageModel
from img_eval.runtime_types import ConditioningImage
from tests.golden_support import REPO_ROOT


class _ZImageLikePipeline:
    """Checks what ``ZImagePipeline.encode_prompt`` asserts: as many negative prompts as prompts."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        negative = kwargs.get("negative_prompt")
        negative = [negative] if isinstance(negative, str) else negative
        assert negative is None or len(negative) == len(kwargs["prompt"])
        self.calls.append(kwargs)
        return SimpleNamespace(images=[Image.new("RGB", (4, 4)) for _ in kwargs["prompt"]])


def test_z_image_batches_with_the_shipped_negative_prompt() -> None:
    run = load_launch_config(REPO_ROOT / "configs" / "models" / "z_image.yaml").runs[0]
    settings = run.adapter_kwargs
    model = ZImageModel.__new__(ZImageModel)
    model.device = "cpu"  # set by __init__ (_setup_distributed)
    model.pipeline, model._edit_pipeline = _ZImageLikePipeline(), _ZImageLikePipeline()
    model._pipeline_call_params = set(inspect.signature(ZImagePipeline.__call__).parameters)
    model._edit_pipeline_call_params = set(inspect.signature(ZImageImg2ImgPipeline.__call__).parameters)
    model.width, model.height = settings["width"], settings["height"]
    model.num_inference_steps, model.guidance_scale = settings["num_inference_steps"], settings["guidance_scale"]
    model.cfg_truncation = None
    model.cfg_normalization, model.negative_prompt = settings["cfg_normalization"], settings["negative_prompt"]
    model.diffusers_kwargs = {}

    batch = run.batch_size
    t2i = [Instance(arguments=(f"p{i}", f"/tmp/{i}.png", f"id-{i}", i, "default")) for i in range(batch)]
    assert len(model.generate(t2i)) == batch
    assert model.pipeline.calls[0]["negative_prompt"] == [settings["negative_prompt"]] * batch

    source = (ConditioningImage(role="source", image=Image.new("RGB", (8, 8))),)
    edits = [Instance(arguments=(f"e{i}", f"/tmp/e{i}.png", f"e-{i}", i, "default"), conditioning_images=source)
             for i in range(2)]
    assert len(model.generate(edits)) == 2


class _SizeKeepingImg2Img(_ZImageLikePipeline):
    """Like ZImageImg2ImgPipeline: every image of the batch at the call's height and width, which must be multiples of
    16 (the pipeline raises otherwise)."""

    def __call__(self, **kwargs: Any) -> Any:
        assert kwargs["width"] % 16 == 0 and kwargs["height"] % 16 == 0
        super().__call__(**kwargs)
        size = (kwargs["width"], kwargs["height"])
        return SimpleNamespace(images=[Image.new("RGB", size, (int(p[1:]), 0, 0)) for p in kwargs["prompt"]])


def test_z_image_edits_each_source_at_its_own_size_up_to_the_t2i_area() -> None:
    """ZImage edits each source image individually at dimensions padded to multiples of 16,
    preserving aspect ratios and bounding memory usage."""
    model = ZImageModel.__new__(ZImageModel)
    model.device = "cpu"
    model.pipeline, model._edit_pipeline = _ZImageLikePipeline(), _SizeKeepingImg2Img()
    model._edit_pipeline_call_params = set(inspect.signature(ZImageImg2ImgPipeline.__call__).parameters)
    model.width, model.height, model.num_inference_steps, model.guidance_scale = 1024, 1024, 50, 4.0
    model.negative_prompt, model.diffusers_kwargs = "", {}
    model.cfg_normalization, model.cfg_truncation = None, None
    sizes = [(1024, 1024), (1247, 1882), (640, 480), (1024, 1024)]
    edits = [
        Instance(arguments=(f"e{i}", f"/tmp/e{i}.png", f"e-{i}", i, "default"),
                 conditioning_images=(ConditioningImage(role="source", image=Image.new("RGB", size)),))
        for i, size in enumerate(sizes)
    ]

    outputs = model.generate(edits)

    calls = model._edit_pipeline.calls
    assert [call["prompt"] for call in calls] == [["e0", "e3"], ["e1"], ["e2"]]
    for call in calls:
        assert {image.size for image in call["image"]} == {(call["width"], call["height"])}
        assert call["negative_prompt"] == [""] * len(call["prompt"])
    assert [output.getpixel((0, 0))[0] for output in outputs] == [0, 1, 2, 3]
    assert [output.size for output in outputs] == [(1024, 1024), (832, 1248), (640, 480), (1024, 1024)]


def test_cfg_truncation_reaches_the_pipeline_under_the_pipeline_s_name() -> None:
    """`ZImagePipeline.__call__` calls its CFG truncation `cfg_truncation`. The adapter's option has the same name
    and is passed on; left unset, the pipeline's default applies."""
    assert "cfg_truncation" in inspect.signature(ZImagePipeline.__call__).parameters
    model = ZImageModel.__new__(ZImageModel)
    model.device = "cpu"
    model.pipeline = _ZImageLikePipeline()
    model._pipeline_call_params = set(inspect.signature(ZImagePipeline.__call__).parameters)
    model.width, model.height, model.num_inference_steps, model.guidance_scale = 1024, 1024, 50, 4.0
    model.negative_prompt, model.cfg_normalization, model.diffusers_kwargs = "", False, {}
    t2i = [Instance(arguments=(f"p{i}", f"/tmp/{i}.png", f"id-{i}", i, "default")) for i in range(2)]

    model.cfg_truncation = 0.5
    model.generate(t2i)
    model.cfg_truncation = None  # not set in the launch file: the pipeline's default applies
    model.generate(t2i)

    assert model.pipeline.calls[0]["cfg_truncation"] == 0.5
    assert "cfg_truncation" not in model.pipeline.calls[1]


def test_edits_get_the_two_cfg_options_too() -> None:
    """Edits run through `ZImageImg2ImgPipeline`, which takes `cfg_normalization` and `cfg_truncation` like the
    text-to-image pipeline: a launch file's values apply to both kinds of request, and unset ones are left to the
    pipeline's defaults."""
    edit_params = set(inspect.signature(ZImageImg2ImgPipeline.__call__).parameters)
    assert {"cfg_normalization", "cfg_truncation"} <= edit_params
    model = ZImageModel.__new__(ZImageModel)
    model.device = "cpu"
    model.pipeline, model._edit_pipeline = _ZImageLikePipeline(), _ZImageLikePipeline()
    model._edit_pipeline_call_params = edit_params
    model.width, model.height, model.num_inference_steps, model.guidance_scale = 1024, 1024, 50, 4.0
    model.negative_prompt, model.diffusers_kwargs = "", {}
    source = (ConditioningImage(role="source", image=Image.new("RGB", (64, 64))),)
    edits = [Instance(arguments=("e0", "/tmp/e0.png", "e-0", 0, "default"), conditioning_images=source)]

    model.cfg_normalization, model.cfg_truncation = True, 0.5
    model.generate(edits)
    model.cfg_normalization, model.cfg_truncation = None, None
    model.generate(edits)

    first, second = model._edit_pipeline.calls
    assert (first["cfg_normalization"], first["cfg_truncation"]) == (True, 0.5)
    assert "cfg_normalization" not in second and "cfg_truncation" not in second


def test_cfg_truncation_has_no_other_spelling() -> None:
    """The option is spelled as the pipeline spells it: `cfg_trunc_ratio`, which no pipeline parameter is called,
    is rejected like any key the adapter does not have."""
    from img_eval.config import RunConfig
    from img_eval.inference.factory import build_t2i_model

    run = RunConfig(model_name="z_image", model_path="Tongyi-MAI/Z-Image", benchmark="b",
                    adapter_kwargs={"cfg_trunc_ratio": 0.5})
    with pytest.raises(TypeError, match="unexpected keyword argument 'cfg_trunc_ratio'"):
        build_t2i_model(run)
