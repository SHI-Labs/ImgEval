"""`adapter: modular_diffusers` runs a diffusers `ModularPipeline` from YAML; FLUX.3 and MiniMax-H3-Image ship as
configs of it. A stand-in with the `ModularPipeline` surface the adapter uses records what it is asked to do."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image

from img_eval.config import load_launch_config
from img_eval.inference.base import Instance
from img_eval.inference.factory import build_t2i_model
from img_eval.models import modular_diffusers
from img_eval.runtime_types import ConditioningImage
from tests.golden_support import REPO_ROOT

# Top-level blocks of the stand-in pipeline, the components each needs, and the inputs each reads.
BLOCKS = {
    "prompt_upsampler": (["prompt_upsampler"], ["prompt", "max_new_tokens"]),
    "text_encoder": (["text_encoder"], ["prompt"]),
    "denoise": (["transformer"], ["width", "height", "generator", "num_inference_steps"]),
    "decode": (["vae"], ["output_type"]),
}


class _Blocks:
    def __init__(self, sub_blocks: dict[str, Any]) -> None:
        self.sub_blocks = sub_blocks

    @property
    def input_names(self) -> list[str]:
        return sorted({name for _, inputs in self.sub_blocks.values() for name in inputs})

    def init_pipeline(self, model_path: str, components_manager: Any = None) -> _ModularPipeline:
        return _ModularPipeline(model_path, self, components_manager)


class _ModularPipeline:
    events: list[Any] = []  # what the adapter did, in order
    unloadable: set[str] = set()  # components whose weights "fail" to load

    def __init__(self, model_path: str, blocks: _Blocks, components_manager: Any) -> None:
        self.model_path, self._blocks, self.components_manager = model_path, blocks, components_manager
        for _, (components, _) in blocks.sub_blocks.items():
            for name in components:
                setattr(self, name, None)

    @classmethod
    def from_pretrained(
        cls, model_path: str, components_manager: Any = None, trust_remote_code: bool | None = None
    ) -> _ModularPipeline:
        cls.events.append(("from_pretrained", model_path, trust_remote_code))
        return cls(model_path, _Blocks(dict(BLOCKS)), components_manager)

    @property
    def blocks(self) -> _Blocks:
        return copy.deepcopy(self._blocks)  # a copy, as in diffusers

    @property
    def pretrained_component_names(self) -> list[str]:
        return [name for components, _ in self._blocks.sub_blocks.values() for name in components]

    def get_component_spec(self, name: str) -> Any:
        return SimpleNamespace(pretrained_model_name_or_path=self.model_path)

    def load_components(self, **kwargs: Any) -> None:
        self.events.append(("load_components", self.pretrained_component_names, kwargs))
        for name in self.pretrained_component_names:
            if name not in self.unloadable:  # diffusers only warns about a component that fails to load
                setattr(self, name, object())

    def to(self, device: Any) -> _ModularPipeline:
        self.events.append(("to", str(device)))
        return self

    def set_progress_bar_config(self, **_: Any) -> None:
        pass

    def __call__(self, output: str | None = None, **kwargs: Any) -> Any:
        self.events.append(("call", output, kwargs))
        size = (kwargs.get("width", 8), kwargs.get("height", 8))
        return [Image.new("RGB", size, (len(kwargs["prompt"]) % 256, 0, 0))]


class _ComponentsManager:
    def enable_auto_cpu_offload(self, device: Any = None) -> None:
        _ModularPipeline.events.append(("auto_cpu_offload", str(device)))


@pytest.fixture
def modular(monkeypatch: pytest.MonkeyPatch) -> type[_ModularPipeline]:
    monkeypatch.setattr(_ModularPipeline, "events", [])
    monkeypatch.setattr(_ModularPipeline, "unloadable", set())
    monkeypatch.setattr(modular_diffusers, "ModularPipeline", _ModularPipeline)
    monkeypatch.setattr(modular_diffusers, "ComponentsManager", _ComponentsManager)
    return _ModularPipeline


def _request(prompt: str, seed: int | None = 0, edit: bool = False) -> Instance:
    images = (ConditioningImage(role="source", image=Image.new("RGB", (8, 8))),) if edit else ()
    return Instance.from_generation(
        prompt=prompt, save_path="/tmp/out.png", prompt_id=prompt, sample_index=0, subset=None, idx=0, benchmark="b",
        conditioning_images=images, seed=seed,
    )


def _events(modular: type[_ModularPipeline], kind: str) -> list[Any]:
    return [event for event in modular.events if event[0] == kind]


def test_flux_3_config_encodes_the_prompt_as_written(modular: type[_ModularPipeline]) -> None:
    """The prompt upsampler block is removed before loading, so its language model is never loaded; the VAE stays in
    float32; every request is one call with its own seeded generator."""
    run = load_launch_config(REPO_ROOT / "configs" / "models" / "flux_3_image_klein.yaml").runs[0]
    assert (run.adapter, run.model_path) == ("modular_diffusers", "black-forest-labs/flux-3-image-klein")
    assert run.batch_size == 1
    model = build_t2i_model(run)

    assert _events(modular, "from_pretrained") == [("from_pretrained", "black-forest-labs/flux-3-image-klein", None)]
    ((_, loaded, load_kwargs),) = _events(modular, "load_components")
    assert loaded == ["text_encoder", "transformer", "vae"]
    assert load_kwargs == {"dtype": {"default": torch.bfloat16, "vae": torch.float32}}
    assert _events(modular, "to") == [("to", model.device)] and not _events(modular, "auto_cpu_offload")

    images = model.generate([_request("a red cube", seed=5), _request("two blue spheres", seed=6)])
    calls = _events(modular, "call")
    assert [call[2]["prompt"] for call in calls] == ["a red cube", "two blue spheres"]  # one prompt per call
    assert [image.getpixel((0, 0))[0] for image in images] == [len("a red cube"), len("two blue spheres")]
    assert all(call[1] == "images" for call in calls)
    assert [call[2]["generator"].initial_seed() for call in calls] == [5, 6]
    # Steps and guidance are the checkpoint's own: the config sets neither, and unset settings are not passed.
    assert all(set(call[2]) == {"prompt", "width", "height", "generator"} for call in calls)
    assert all((call[2]["width"], call[2]["height"]) == (1024, 1024) for call in calls)


def test_minimax_h3_image_config_offloads_and_seeds_on_the_cpu(modular: type[_ModularPipeline]) -> None:
    run = load_launch_config(REPO_ROOT / "configs" / "models" / "minimax_h3_image.yaml").runs[0]
    assert (run.adapter, run.model_path) == ("modular_diffusers", "MiniMaxAI/MiniMax-H3-Image")
    model = build_t2i_model(run)

    # Components stay with the manager, which moves them to the adapter's device as blocks need them.
    assert _events(modular, "auto_cpu_offload") == [("auto_cpu_offload", model.device)] and not _events(modular, "to")
    ((_, loaded, load_kwargs),) = _events(modular, "load_components")
    assert loaded == ["prompt_upsampler", "text_encoder", "transformer", "vae"]  # no block removed
    assert load_kwargs == {"dtype": {"default": torch.bfloat16}}

    model.generate([_request("a red cube", seed=7)])
    ((_, _, call),) = _events(modular, "call")
    assert call["generator"].device.type == "cpu" and call["generator"].initial_seed() == 7


def test_settings_the_blocks_do_not_take_are_dropped(
    modular: type[_ModularPipeline], caplog: pytest.LogCaptureFixture
) -> None:
    model = modular_diffusers.ModularPipelineModel(
        "mine", "org/model", width=512, height=768, num_inference_steps=12, guidance_scale=3.0,
        negative_prompt="blurry", diffusers_kwargs={"max_new_tokens": 64}, pipeline_load_kwargs={"variant": "fp16"},
        trust_remote_code=True,
    )
    assert _events(modular, "from_pretrained") == [("from_pretrained", "org/model", True)]
    assert _events(modular, "load_components")[0][2]["variant"] == "fp16"
    (image,) = model.generate([_request("a red cube", seed=None)])
    ((_, _, call),) = _events(modular, "call")
    # guidance_scale and negative_prompt are not inputs of these blocks; diffusers_kwargs pass as they are.
    assert call == {
        "prompt": "a red cube", "width": 512, "height": 768, "num_inference_steps": 12, "max_new_tokens": 64,
    }
    assert image.size == (512, 768)
    # The two dropped settings are named once, when the model is built.
    assert [record.getMessage() for record in caplog.records if "takes no" in record.getMessage()] == [
        "mine: _ModularPipeline takes no guidance_scale, negative_prompt; the launch file sets them without effect"
    ]


def test_unknown_block_and_unloaded_component_are_reported(modular: type[_ModularPipeline]) -> None:
    with pytest.raises(ValueError, match=r"remove_blocks names \['upsampler'\].*prompt_upsampler"):
        modular_diffusers.ModularPipelineModel("mine", "org/model", remove_blocks=["upsampler"])

    modular.unloadable = {"transformer"}
    with pytest.raises(RuntimeError, match=r"components \['transformer'\] of org/model did not load"):
        modular_diffusers.ModularPipelineModel("mine", "org/model")


def test_a_pipeline_newer_than_the_installed_diffusers_names_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    """diffusers raises AttributeError for a pipeline class it does not have yet (a model released after it)."""

    def from_pretrained(model_path: str, **_: Any) -> Any:
        raise AttributeError("module diffusers has no attribute Flux3DistilledModularPipeline")

    monkeypatch.setattr(modular_diffusers.ModularPipeline, "from_pretrained", from_pretrained)
    message = r"cannot build the modular pipeline of org/new-model .*pip install -U diffusers"
    with pytest.raises(RuntimeError, match=message):
        modular_diffusers.ModularPipelineModel("mine", "org/new-model")


def test_a_gated_repository_names_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without access, diffusers says the repository has no pipeline config; the Hub's 401 is the cause behind it."""

    def from_pretrained(model_path: str, **_: Any) -> Any:
        denied = OSError("401 Client Error")
        denied.response = SimpleNamespace(status_code=401)  # type: ignore[attr-defined]
        try:
            raise denied
        except OSError as cause:
            raise OSError(f"Failed to load config from '{model_path}'") from cause

    monkeypatch.setattr(modular_diffusers.ModularPipeline, "from_pretrained", from_pretrained)
    with pytest.raises(RuntimeError, match=r"denied access to org/gated-model .*hf auth login"):
        modular_diffusers.ModularPipelineModel("mine", "org/gated-model")

    def missing(model_path: str, **_: Any) -> Any:
        raise OSError(f"Failed to load config from '{model_path}'")

    monkeypatch.setattr(modular_diffusers.ModularPipeline, "from_pretrained", missing)
    with pytest.raises(OSError, match="Failed to load config from 'org/typo'"):
        modular_diffusers.ModularPipelineModel("mine", "org/typo")


def test_edit_requests_are_rejected(modular: type[_ModularPipeline]) -> None:
    model = modular_diffusers.ModularPipelineModel("mine", "org/model")
    assert model.generate([]) == []
    with pytest.raises(ValueError, match="does not support image editing"):
        model.generate([_request("make it red", edit=True)])
