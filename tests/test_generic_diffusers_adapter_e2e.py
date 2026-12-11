"""`adapter: diffusers` runs any diffusers pipeline from YAML alone; built-in models such as `sana` are presets."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from img_eval.config import load_launch_config
from img_eval.inference.base import Instance
from img_eval.inference.factory import build_t2i_model
from img_eval.models import generic_diffusers
from img_eval.runtime_types import ConditioningImage
from tests.golden_support import REPO_ROOT, run_cli


class FakePipeline:
    """Stands in for a diffusers pipeline: ``from_pretrained``, placement methods, and ``__call__`` -> ``.images``."""

    @classmethod
    def from_pretrained(cls, model_path: str, **kwargs: Any) -> FakePipeline:
        _record({"from_pretrained": model_path, "dtype": str(kwargs.get("dtype"))})
        return cls()

    def to(self, device: Any) -> FakePipeline:
        _record({"to": str(device)})
        return self

    def set_progress_bar_config(self, **_: Any) -> None:
        pass

    def __call__(
        self,
        prompt: list[str],
        width: int = 64,
        height: int = 64,
        num_inference_steps: int = 1,
        image: list[Image.Image] | None = None,
        num_images_per_prompt: int = 1,
    ) -> Any:
        _record(
            {
                "prompts": len(prompt),
                "width": width,
                "num_inference_steps": num_inference_steps,
                "images_in": [list(item.size) for item in image] if image is not None else None,
                "num_images_per_prompt": num_images_per_prompt,
            }
        )

        class _Output:
            images = [Image.new("RGB", (width, height), (10, 20, 30)) for _ in prompt]

        return _Output()


def _record(entry: dict[str, Any]) -> None:
    with open(os.environ["FAKE_PIPELINE_LOG"], "a", encoding="utf-8") as fp:
        fp.write(json.dumps(entry) + "\n")


def test_generic_diffusers_adapter_runs_a_pipeline_class_from_yaml(tmp_path: Path) -> None:
    launch = tmp_path / "launch.yaml"
    launch.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: fake_diffusers",
                "  model_path: org/fake",
                "  adapter: diffusers",
                f"  pipeline_class: {__name__}:FakePipeline",
                "  dtype: float16",
                "  width: 48",
                "  height: 32",
                "  num_inference_steps: 3",
                "  guidance_scale: 7.0",  # not a FakePipeline parameter: dropped
                "  batch_size: 2",
                "general:",
                "  skip_evaluation: true",
                f"  output_dir: {tmp_path / 'out'}",
                f"  dataset_dir: {tmp_path / 'datasets'}",
                "evaluation:",
                "  benchmark: golden_t2i, golden_edit",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    log = tmp_path / "pipeline.jsonl"
    proc = run_cli(launch, {"FAKE_PIPELINE_LOG": str(log)})

    # The run's log names the dropped setting once: the model is built once for the two benchmarks.
    dropped = "fake_diffusers: FakePipeline takes no guidance_scale; the launch file sets it without effect"
    assert (proc.stdout + proc.stderr).count(dropped) == 1
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert entries[0] == {"from_pretrained": "org/fake", "dtype": "torch.float16"}
    assert entries[1] == {"to": "cpu"}
    assert sum(1 for entry in entries if "from_pretrained" in entry) == 1, "one model for both benchmarks"
    calls = [entry for entry in entries if "prompts" in entry]
    assert all(call["width"] == 48 and call["num_inference_steps"] == 3 for call in calls)
    assert all(call["num_images_per_prompt"] == 1 for call in calls)
    assert any(call["images_in"] is None and call["prompts"] == 2 for call in calls)  # text-to-image, batched
    edits = [call for call in calls if call["images_in"]]
    assert edits and all(call["prompts"] == 1 and len(call["images_in"]) == 1 for call in edits)  # one edit per call
    t2i = sorted((tmp_path / "out" / "runs" / "fake_diffusers" / "fake" / "golden_t2i" / "gen").glob("*.png"))
    assert t2i and all(Image.open(path).size == (48, 32) for path in t2i)


def _fake_pipeline_class(name: str) -> type:
    """A recorder with the real diffusers pipeline's call signature, so settings are filtered as in a real run."""
    import diffusers

    real = getattr(diffusers, name)

    class Recorder:
        def __init__(self, load_kwargs: dict[str, Any]) -> None:
            self.name, self.load_kwargs, self.calls = name, load_kwargs, []

        @classmethod
        def from_pretrained(cls, model_path: str, **kwargs: Any) -> Recorder:
            return cls(kwargs)

        def to(self, device: Any) -> Recorder:
            return self

        def set_progress_bar_config(self, **_: Any) -> None:
            pass

        def __call__(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return type("Output", (), {"images": [Image.new("RGB", (4, 4)) for _ in kwargs["prompt"]]})()

    Recorder.__call__.__signature__ = inspect.signature(real.__call__)  # type: ignore[attr-defined]
    return Recorder


def _request(edit: bool) -> Instance:
    images = (ConditioningImage(role="source", image=Image.new("RGB", (8, 8))),) if edit else ()
    return Instance(arguments=("a red cube", "/tmp/out.png", "id-0", 0, "default"), conditioning_images=images)


@pytest.mark.parametrize(
    ("config", "pipeline_class", "expected_call"),
    [
        ("auraflow", "AuraFlowPipeline", {"guidance_scale": 3.5}),
        ("cogview", "CogView4Pipeline", {"guidance_scale": 3.5}),
        ("ernie_image", "ErnieImagePipeline", {"use_pe": True, "width": 848}),
        ("firered_image_edit", "QwenImageEditPlusPipeline", {"true_cfg_scale": 4.0, "negative_prompt": " "}),
        ("kolors", "KolorsPipeline", {"guidance_scale": 5.0}),
        ("krea", "Krea2Pipeline", {"num_inference_steps": 8, "guidance_scale": 0.0}),
        ("lumina_2", "Lumina2Pipeline", {"cfg_trunc_ratio": 0.25, "cfg_normalization": True}),
        ("pixart", "PixArtSigmaPipeline", {"num_inference_steps": 20}),
        ("sana", "SanaPipeline", {"num_inference_steps": 20}),
        ("sana_sprint", "SanaSprintPipeline", {"num_inference_steps": 2}),
    ],
)
def test_builtin_diffusers_presets(
    monkeypatch: pytest.MonkeyPatch, config: str, pipeline_class: str, expected_call: dict[str, Any]
) -> None:
    monkeypatch.setattr(generic_diffusers, "_pipeline_class", _fake_pipeline_class)
    run = load_launch_config(REPO_ROOT / "configs" / "models" / f"{config}.yaml").runs[0]
    model = build_t2i_model(run)

    assert (model.pipeline.name, str(model.pipeline.load_kwargs["dtype"])) == (
        pipeline_class,
        f"torch.{run.adapter_kwargs['dtype']}",
    )
    edit_only = config == "firered_image_edit"
    assert len(model.generate([_request(edit=edit_only)])) == 1
    call = model.pipeline.calls[0]
    assert call["prompt"] == ["a red cube"] and call["num_images_per_prompt"] == 1
    assert {key: call.get(key) for key in expected_call} == expected_call
    with pytest.raises(ValueError, match="is edit-only" if edit_only else "does not support image editing"):
        model.generate([_request(edit=not edit_only)])


def test_cpu_offload_targets_the_adapter_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU offloading targets the adapter's assigned device rather than defaulting to cuda:0 on multi-GPU ranks."""
    offloaded: list[Any] = []

    def offloadable_pipeline_class(name: str) -> type:
        class Offloadable(_fake_pipeline_class(name)):  # type: ignore[misc]
            def enable_model_cpu_offload(self, gpu_id: int | None = None, device: Any = None) -> None:
                offloaded.append(device)

        return Offloadable

    monkeypatch.setattr(generic_diffusers, "_pipeline_class", offloadable_pipeline_class)
    run = load_launch_config(REPO_ROOT / "configs" / "models" / "sana.yaml").runs[0]
    run = run.model_copy(update={"adapter_kwargs": {**run.adapter_kwargs, "model_cpu_offload": True}})
    model = build_t2i_model(run)
    assert offloaded == [model.device]


def test_diffusers_adapters_draw_each_image_from_its_request_s_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    """One generator per request, seeded with `request.seed`: an image depends on its own seed, not on the requests
    that share its pipeline call (batch size, multi-GPU sharding, resuming)."""
    monkeypatch.setattr(generic_diffusers, "_pipeline_class", _fake_pipeline_class)

    def seeded(seed: int, edit: bool = False) -> Instance:
        images = (ConditioningImage(role="source", image=Image.new("RGB", (8, 8))),) if edit else ()
        return Instance.from_generation(
            prompt="a red cube", save_path="/tmp/out.png", prompt_id=f"id-{seed}", sample_index=0, subset=None,
            idx=0, benchmark="b", conditioning_images=images, seed=seed,
        )

    sana = build_t2i_model(load_launch_config(REPO_ROOT / "configs" / "models" / "sana.yaml").runs[0])
    sana.generate([seeded(5), seeded(6)])
    assert [g.initial_seed() for g in sana.pipeline.calls[0]["generator"]] == [5, 6]

    firered = build_t2i_model(load_launch_config(REPO_ROOT / "configs" / "models" / "firered_image_edit.yaml").runs[0])
    firered.generate([seeded(7, edit=True), seeded(8, edit=True)])  # one pipeline call per edit
    assert [[g.initial_seed() for g in call["generator"]] for call in firered.pipeline.calls] == [[7], [8]]
