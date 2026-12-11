"""The image-to-image pipeline that an adapter builds for edit requests shares the text-to-image model, in the dtype
that model was loaded with, and gets the launch file's sampling settings as the text-to-image pipeline does."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from diffusers import DDIMPipeline, DDPMPipeline, DDPMScheduler, UNet2DModel
from PIL import Image

from img_eval.inference.base import Instance
from img_eval.models import flux, qwen_image, stable_diffusion, z_image
from img_eval.models._diffusers import edit_pipeline
from img_eval.runtime_types import ConditioningImage


def test_the_shared_model_keeps_its_dtype() -> None:
    """diffusers' `from_pipe` casts the components it shares; given no dtype it casts them to float32."""
    unet = UNet2DModel(
        sample_size=8, in_channels=3, out_channels=3, layers_per_block=1, block_out_channels=(8, 8),
        norm_num_groups=4, down_block_types=("DownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "UpBlock2D"),
    ).to(torch.bfloat16)
    pipeline = DDPMPipeline(unet=unet, scheduler=DDPMScheduler())

    edit = edit_pipeline(DDIMPipeline, pipeline, torch.bfloat16)

    assert edit.unet is pipeline.unet
    assert pipeline.unet.dtype == torch.bfloat16


def _stand_in(pipeline_cls: type, record: dict[str, Any]) -> Any:
    def __call__(self: Any, **kwargs: Any) -> Any:
        record.setdefault("calls", []).append(kwargs)
        return SimpleNamespace(images=[Image.new("RGB", (16, 16)) for _ in kwargs["prompt"]])

    __call__.__signature__ = inspect.signature(pipeline_cls.__call__)  # type: ignore[attr-defined]
    members = {
        "__call__": __call__,
        "to": lambda self, *args, **kwargs: self,
        "set_progress_bar_config": lambda self, **kwargs: record.setdefault("bars", []).append(kwargs),
    }
    return type(pipeline_cls.__name__, (), members)()


@pytest.mark.parametrize(
    ("module", "adapter", "t2i", "img2img", "model_path", "dtype", "loaded"),
    [
        (z_image, "ZImageModel", "ZImagePipeline", "ZImageImg2ImgPipeline", "Tongyi-MAI/Z-Image", "auto", "float16"),
        (z_image, "ZImageModel", "ZImagePipeline", "ZImageImg2ImgPipeline", "Tongyi-MAI/Z-Image", "bfloat16",
         "bfloat16"),
        (flux, "FluxModel", "FluxPipeline", "FluxImg2ImgPipeline", "black-forest-labs/FLUX.1-dev", "auto",
         "bfloat16"),
        (qwen_image, "QwenImageModel", "QwenImagePipeline", "QwenImageImg2ImgPipeline", "Qwen/Qwen-Image-2512",
         "bfloat16", "bfloat16"),
        (stable_diffusion, "StableDiffusionModel", "StableDiffusion3Pipeline", "StableDiffusion3Img2ImgPipeline",
         "stabilityai/stable-diffusion-3.5-medium", "auto", "bfloat16"),
        (stable_diffusion, "StableDiffusionModel", "StableDiffusionXLPipeline", "StableDiffusionXLImg2ImgPipeline",
         "stabilityai/stable-diffusion-xl-base-1.0", "auto", "float16"),
    ],
)
def test_the_adapter_builds_its_edit_pipeline_in_the_loaded_dtype(
    monkeypatch: pytest.MonkeyPatch, module: Any, adapter: str, t2i: str, img2img: str, model_path: str, dtype: str,
    loaded: str,
) -> None:
    record: dict[str, Any] = {}

    def from_pretrained(path: str, **kwargs: Any) -> Any:
        record["loaded"] = kwargs["dtype"]
        return _stand_in(getattr(module, t2i), record)

    def from_pipe(pipeline: Any, **kwargs: Any) -> Any:
        record.update(shared=pipeline, edit_kwargs=kwargs)
        return _stand_in(getattr(module, img2img), record)

    monkeypatch.setattr(getattr(module, t2i), "from_pretrained", from_pretrained)
    monkeypatch.setattr(getattr(module, img2img), "from_pipe", from_pipe)
    model = getattr(module, adapter)("mine", model_path, device="cpu", dtype=dtype)
    source = (ConditioningImage(role="source", image=Image.new("RGB", (64, 64))),)
    request = Instance(arguments=("make it red", "/tmp/out.png", "id-0", 0, "default"), conditioning_images=source)

    assert len(model.generate([request])) == 1
    assert len(model.generate([request])) == 1  # the edit pipeline is built once

    assert record["loaded"] is getattr(torch, loaded)
    assert record["shared"] is model.pipeline
    assert record["edit_kwargs"] == {"dtype": getattr(torch, loaded)}
    assert record["bars"][-1] == {"disable": True}


@pytest.mark.parametrize(
    ("module", "adapter", "t2i", "img2img", "model_path"),
    [
        (flux, "FluxModel", "FluxPipeline", "FluxImg2ImgPipeline", "black-forest-labs/FLUX.1-dev"),
        (qwen_image, "QwenImageModel", "QwenImagePipeline", "QwenImageImg2ImgPipeline", "Qwen/Qwen-Image-2512"),
    ],
)
def test_an_edit_gets_the_true_cfg_scale_the_launch_file_sets(
    monkeypatch: pytest.MonkeyPatch, module: Any, adapter: str, t2i: str, img2img: str, model_path: str
) -> None:
    """Both image-to-image pipelines take `true_cfg_scale`; without it an edit ran at the pipeline's default while
    text-to-image ran at the launch file's value."""
    record: dict[str, Any] = {}
    monkeypatch.setattr(
        getattr(module, t2i), "from_pretrained", lambda path, **kwargs: _stand_in(getattr(module, t2i), record)
    )
    monkeypatch.setattr(
        getattr(module, img2img), "from_pipe", lambda pipeline, **kwargs: _stand_in(getattr(module, img2img), record)
    )
    source = (ConditioningImage(role="source", image=Image.new("RGB", (64, 64))),)
    request = Instance(arguments=("make it red", "/tmp/out.png", "id-0", 0, "default"), conditioning_images=source)

    model = getattr(module, adapter)("mine", model_path, device="cpu", true_cfg_scale=2.5, negative_prompt="blurry")
    model.generate([request])
    assert (record["calls"][-1]["true_cfg_scale"], record["calls"][-1]["negative_prompt"]) == (2.5, "blurry")

    unset = getattr(module, adapter)("mine", model_path, device="cpu")
    unset.generate([request])
    assert "true_cfg_scale" not in record["calls"][-1]  # the pipeline's own default
