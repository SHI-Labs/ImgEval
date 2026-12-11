"""A setting the launch file sets and the pipeline's call does not take is named in one WARNING at model build; no
shipped config sets one."""

from __future__ import annotations

import inspect
import logging
from types import SimpleNamespace
from typing import Any

import diffusers
import pytest
import transformers
from PIL import Image

from img_eval.config import load_launch_config
from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.factory import build_t2i_model
from img_eval.models import glm_image
from img_eval.models._diffusers import warn_unused_settings
from tests.golden_support import CONFIG_ROOT, REPO_ROOT

# The adapters that load a pipeline class of the installed diffusers and filter their settings by its call signature.
# deepgen and modular_diffusers do the same with a pipeline that the model's repository defines.
PIPELINE_CLASS_ADAPTERS = {
    "auraflow", "cogview", "ernie_image", "firered_image_edit", "kolors", "krea", "lumina_2", "pixart", "sana",
    "flux", "z_image", "qwen_image", "glm_image", "joyai_image", "instruct_pix2pix", "stable_diffusion", "hunyuan",
    "omnigen", "hidream", "longcat_image",
}


class _Adapter(BaseImageModel):
    def __init__(self, model_name: str, model_path: str, width: int = 512, guidance_scale: float | None = None) -> None:
        super().__init__(model_name, model_path)

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        return []


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


def test_only_what_the_launch_file_sets_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    """A value that is None or the constructor's own default did not come from the launch file."""
    adapter = _Adapter("mine", "org/model")

    warn_unused_settings(adapter, "SomePipeline", {"prompt"}, {"width": 512, "guidance_scale": None})
    assert _warnings(caplog) == []

    warn_unused_settings(adapter, "SomePipeline", {"prompt"}, {"width": 768, "guidance_scale": None})
    assert _warnings(caplog) == ["mine: SomePipeline takes no width; the launch file sets it without effect"]
    caplog.clear()

    warn_unused_settings(adapter, "SomePipeline", {"prompt", "width"}, {"width": 768, "guidance_scale": 4.0})
    assert _warnings(caplog) == ["mine: SomePipeline takes no guidance_scale; the launch file sets it without effect"]
    caplog.clear()

    warn_unused_settings(adapter, "SomePipeline", {"prompt"}, {"width": 768, "guidance_scale": 4.0})
    assert _warnings(caplog) == [
        "mine: SomePipeline takes no guidance_scale, width; the launch file sets them without effect"
    ]


@pytest.fixture
def real_signatures(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every diffusers pipeline class loads as a stand-in with the class's name and call signature; returns the
    keyword arguments of the calls made."""
    calls: list[dict[str, Any]] = []

    def stand_in(cls: type) -> Any:
        def __call__(self: Any, **kwargs: Any) -> Any:
            calls.append(kwargs)
            prompt = kwargs["prompt"]
            return SimpleNamespace(images=[Image.new("RGB", (4, 4))] * (len(prompt) if isinstance(prompt, list) else 1))

        __call__.__signature__ = inspect.signature(cls.__call__)  # type: ignore[attr-defined]
        guider = SimpleNamespace(new=lambda **kwargs: guider)
        members = {
            "__call__": __call__,
            "to": lambda self, *args, **kwargs: self,
            "set_progress_bar_config": lambda self, **kwargs: None,
            "enable_model_cpu_offload": lambda self, **kwargs: None,
            "transformer": SimpleNamespace(config=SimpleNamespace(guidance_embeds=False)),
            "guider": guider,
            "ocr_guider": guider,
        }
        return type(cls.__name__, (), members)()

    monkeypatch.setattr(
        diffusers.DiffusionPipeline, "from_pretrained", classmethod(lambda cls, model_path, **kwargs: stand_in(cls))
    )
    # What hidream (I1) and glm_image load next to the pipeline.
    monkeypatch.setattr(
        transformers.LlamaForCausalLM, "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: SimpleNamespace(to=lambda device: None)),
    )
    monkeypatch.setattr(
        transformers.PreTrainedTokenizerFast, "from_pretrained", classmethod(lambda cls, *args, **kwargs: None)
    )
    monkeypatch.setattr(
        glm_image.GlmImageProcessor, "from_pretrained", classmethod(lambda cls, *args, **kwargs: None)
    )
    return calls


def _shipped_runs() -> list[Any]:
    paths = sorted((REPO_ROOT / "configs" / "models").glob("*.yaml"))
    runs = [load_launch_config(path, config_root=CONFIG_ROOT).runs[0] for path in paths if path.stem != "template"]
    return [run for run in runs if (run.adapter or run.model_name) in PIPELINE_CLASS_ADAPTERS]


def test_no_shipped_config_sets_a_setting_its_pipeline_does_not_take(
    real_signatures: list[dict[str, Any]], caplog: pytest.LogCaptureFixture
) -> None:
    runs = _shipped_runs()
    assert {run.adapter or run.model_name for run in runs} == PIPELINE_CLASS_ADAPTERS
    for run in runs:
        build_t2i_model(run)
    assert [message for message in _warnings(caplog) if "takes no" in message] == []


@pytest.mark.parametrize(
    ("config", "settings", "warning"),
    [
        (
            "flux.yaml",  # FLUX.2 has no negative prompt and no true CFG
            {"negative_prompt": "blurry", "true_cfg_scale": 4.0},
            "flux: Flux2KleinPipeline takes no negative_prompt, true_cfg_scale; the launch file sets them without "
            "effect",
        ),
        (
            "omnigen.yaml",  # text_guidance_scale is OmniGen2's name
            {"text_guidance_scale": 5.0},
            "omnigen: OmniGenPipeline takes no text_guidance_scale; the launch file sets it without effect",
        ),
        (
            "qwen_image_2_1.yaml",  # Qwen-Image 2.1 has true CFG only
            {"guidance_scale": 4.0},
            "qwen_image: QwenImage21Pipeline takes no guidance_scale; the launch file sets it without effect",
        ),
        ("hunyuan_image_2_1.yaml", {"guidance_scale": 5.0}, None),  # set on the pipeline's guiders
    ],
)
def test_a_dropped_setting_is_named_once_at_model_build(
    real_signatures: list[dict[str, Any]], caplog: pytest.LogCaptureFixture,
    config: str, settings: dict[str, Any], warning: str | None,
) -> None:
    run = load_launch_config(REPO_ROOT / "configs" / "models" / config, config_root=CONFIG_ROOT).runs[0]
    run = run.model_copy(update={"adapter_kwargs": {**run.adapter_kwargs, **settings}})

    model = build_t2i_model(run)
    request = Instance(arguments=("a red cube", "/tmp/out.png", "id-0", 0, "default"))
    model.generate([request])
    model.generate([request])

    assert [message for message in _warnings(caplog) if "takes no" in message] == ([warning] if warning else [])
    if warning:
        assert not set(settings) & set(real_signatures[-1])  # the pipeline's call did not get them
