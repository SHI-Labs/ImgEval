"""A resumed run (overwrite_existing: false) reuses an image only if it was generated with this run's settings.

Every generated image records, next to the digest of its inputs, the fingerprint of the generation settings
(model_path, adapter, every adapter setting but those that only carry an API adapter's requests, output_format)
and its own seed. `gen/generation_manifest.json` records those settings when images are generated, with the
batch_size, num_gpu and library versions of each session that
wrote images, and the evaluation's run_manifest.json takes its generation part from that file, not from the launch
file. So img_eval's images of two configurations are not scored as one bundle, and the manifest does not name
settings they were not made with.

Images that record no settings (made elsewhere and put into `gen/` to be scored, for example) are
never replaced by overwrite_existing: false: they are kept, and the manifests count them.

The in-process tests drive `run_generation` with a stand-in benchmark and model; the CLI tests run the two cases a
user meets: other settings after a complete run, and a run that died part-way and is resumed.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from img_eval.benchmarks.base import GenerationPlan
from img_eval.cli_paths import evaluation_dir, generation_dir, generation_manifest_file
from img_eval.config import RunConfig
from img_eval.inference.base import BaseImageModel, Instance
from img_eval.pipeline.evaluation import run_evaluation
from img_eval.pipeline.generation import run_generation
from img_eval.pipeline.runtime import Factories
from img_eval.utils.distributed import DistributedContext
from img_eval.utils.images import GenerationRecord, recorded_generation, save_image_atomically
from img_eval.utils.run_manifest import (
    begin_generation_session,
    build_run_manifest,
    generation_fingerprint,
    generation_settings,
    load_generation_manifest,
)
from tests.golden_support import GOLDEN_DIR, REPO_ROOT, run_cli

_PROMPTS = 4
_IMAGES = 8  # 4 prompts x 2 images


class _Benchmark:
    def ensure_dataset(self) -> None:
        return None

    def build_generation_plan(self) -> GenerationPlan:
        samples = [
            {"sample_id": f"sample-{index}", "prompt": f"prompt {index}", "subset": "default"}
            for index in range(_PROMPTS)
        ]
        return GenerationPlan(subset_to_samples={"default": samples})


class _Model(BaseImageModel):
    """Records which files it was asked for; raises on the batch numbered ``fail_on_batch``."""

    def __init__(self, fail_on_batch: int | None = None) -> None:
        super().__init__(model_name="fake", model_path="org/model")
        self.fail_on_batch = fail_on_batch
        self.batches = 0
        self.generated: list[str] = []

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if self.batches == self.fail_on_batch:
            raise RuntimeError("simulated crash")
        self.batches += 1
        self.generated += [Path(request.save_path).name for request in requests]
        return [Image.new("RGB", (8, 8), "white") for _ in requests]


def _run(tmp_path: Path, **overrides: Any) -> RunConfig:
    settings: dict[str, Any] = {
        "model_name": "fake",
        "model_path": "org/model",
        "benchmark": "fingerprint_check",
        "adapter_kwargs": {"width": 64, "api_key": "sk-one", "diffusers_kwargs": {"lora": "style-a"}},
        "batch_size": 2,
        "images_per_prompt": 2,
        "overwrite_existing": False,
        "output_dir": str(tmp_path / "out"),
    }
    return RunConfig(**{**settings, **overrides})


def _with_adapter_kwargs(tmp_path: Path, **changes: Any) -> RunConfig:
    base = _run(tmp_path)
    return base.model_copy(update={"adapter_kwargs": {**base.adapter_kwargs, **changes}})


def _generate(cfg: RunConfig, model: _Model | None = None, distributed: DistributedContext | None = None) -> list[str]:
    """Runs the generation phase and returns the names of the files the model was asked for."""
    model = model or _Model()
    factories = Factories(benchmark=lambda _run: _Benchmark(), model=lambda _run: model)
    run_generation([cfg], distributed=distributed, factories=factories)
    return sorted(model.generated)


def _images(cfg: RunConfig) -> list[Path]:
    return sorted(path for path in generation_dir(cfg).iterdir() if path.suffix != ".json")


def _regeneration_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if "generating them again" in record.getMessage()]


def _kept_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    kept = "are kept, but they do not record the settings"
    return [record.getMessage() for record in caplog.records if kept in record.getMessage()]


def _strip_settings(path: Path, keep_inputs: bool) -> None:
    """Rewrite an image as an img_eval that did not record settings yet wrote it (its inputs digest only), or as
    another tool would (no record at all)."""
    with Image.open(path) as image:
        pixels = image.convert("RGB")
    record = GenerationRecord(inputs=recorded_generation(path).inputs) if keep_inputs else None
    save_image_atomically(pixels, path, record)


# ---------- which settings an image is bound to ----------


_OTHER_SETTINGS = {
    "adapter setting": {"adapter_kwargs": {"width": 32, "api_key": "sk-one", "diffusers_kwargs": {"lora": "style-a"}}},
    "nested adapter setting": {
        "adapter_kwargs": {"width": 64, "api_key": "sk-one", "diffusers_kwargs": {"lora": "style-b"}}
    },
    "added adapter setting": {
        "adapter_kwargs": {
            "width": 64,
            "api_key": "sk-one",
            "diffusers_kwargs": {"lora": "style-a"},
            "dtype": "float16",
        }
    },
    "removed adapter setting": {"adapter_kwargs": {"width": 64, "api_key": "sk-one"}},
    "seed": {"seed": 1},
    "output_format": {"output_format": "webp"},
    "adapter": {"adapter": "another_adapter"},
}


@pytest.mark.parametrize("change", list(_OTHER_SETTINGS))
def test_resumed_run_generates_again_the_images_of_other_settings(
    change: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    first = _run(tmp_path)
    assert len(_generate(first)) == _IMAGES

    changed = first.model_copy(update=_OTHER_SETTINGS[change])
    with caplog.at_level(logging.WARNING):
        assert len(_generate(changed)) == _IMAGES
    # One line for all of them, with their number.
    (warning,) = _regeneration_warnings(caplog)
    assert f"{_IMAGES} existing images in {generation_dir(changed)} were generated with other settings" in warning
    written = sorted(generation_dir(changed).glob(f"*.{changed.output_format}"))
    assert len(written) == _IMAGES
    for path in written:
        record = recorded_generation(path)
        assert record.settings == generation_fingerprint(changed)
        assert record.seed == changed.seed + int(path.stem.rsplit("-", 1)[1])

    # The bundle now holds this configuration's images: they are kept, and nothing is reported.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _generate(changed) == []
    assert _regeneration_warnings(caplog) == []


_SAME_IMAGES = {
    "batch_size": {"batch_size": 5},
    "dataset_limit": {"dataset_limit": 3},
    "dataset_dir": {"dataset_dir": "/data/benchmarks"},
    "launch file": {"launch_path": "/elsewhere/launch.yaml"},
    "eval_random_sample": {"eval_random_sample": True},
    # Credentials are left out of the fingerprint: a rotated key keeps the images.
    "api key": {"adapter_kwargs": {"width": 64, "api_key": "sk-two", "diffusers_kwargs": {"lora": "style-a"}}},
    "adapter named explicitly": {"adapter": "fake"},
}


@pytest.mark.parametrize("change", list(_SAME_IMAGES))
def test_resumed_run_keeps_the_images_when_only_how_they_are_produced_changes(
    change: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    first = _run(tmp_path)
    _generate(first)
    kept = {path: path.stat().st_mtime_ns for path in generation_dir(first).iterdir()}  # the manifest too

    with caplog.at_level(logging.WARNING):
        assert _generate(first.model_copy(update=_SAME_IMAGES[change])) == []
    assert _regeneration_warnings(caplog) == []
    assert {path: path.stat().st_mtime_ns for path in generation_dir(first).iterdir()} == kept


def test_resuming_on_another_number_of_processes_keeps_the_images(tmp_path: Path) -> None:
    cfg = _run(tmp_path)
    _generate(cfg)
    for path in _images(cfg)[:3]:
        path.unlink()
    rank0_of_2 = DistributedContext(enabled=True, world_size=2, rank=0, local_rank=0, is_main_process=True)

    assert len(_generate(cfg, distributed=rank0_of_2)) == 2  # its share of the 3 missing images, nothing else

    sessions = load_generation_manifest(cfg)["sessions"]
    assert [(session["pending_images"], session["num_gpu"]) for session in sessions] == [(_IMAGES, 1), (3, 2)]


def test_more_images_per_prompt_generates_only_the_new_ones(tmp_path: Path) -> None:
    cfg = _run(tmp_path)
    _generate(cfg)
    more = cfg.model_copy(update={"images_per_prompt": 3})

    assert _generate(more) == [f"sample-{index}-2.png" for index in range(_PROMPTS)]


def test_images_that_record_no_settings_are_kept_and_counted(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """overwrite_existing: false does not replace a file because it cannot tell what made it: one image records its
    inputs digest only, another nothing."""
    cfg = _run(tmp_path)
    _generate(cfg)
    images = _images(cfg)
    for index, path in enumerate(images):
        _strip_settings(path, keep_inputs=bool(index % 2))
    assert recorded_generation(images[0]) is None
    inputs_only = recorded_generation(images[1])
    assert inputs_only.encode().split() == ["img_eval", "inputs", inputs_only.inputs]
    kept = {path: path.stat().st_mtime_ns for path in images}

    # Even a run with other settings keeps them: nothing shows which settings they were generated with.
    other = _with_adapter_kwargs(tmp_path, width=32)
    with caplog.at_level(logging.WARNING):
        assert _generate(other) == []
    assert _regeneration_warnings(caplog) == []
    (warning,) = _kept_warnings(caplog)
    assert warning.startswith(f"[GENERATION] {_IMAGES} existing images in {generation_dir(cfg)} are kept")
    assert "overwrite_existing: true generates them again" in warning
    assert {path: path.stat().st_mtime_ns for path in images} == kept
    manifest = load_generation_manifest(other)
    assert manifest["complete"] is True and manifest["fingerprint"] == generation_fingerprint(other)
    assert manifest["unrecorded_images"] == _IMAGES
    assert manifest["sessions"] == []  # no session of these settings wrote an image

    # overwrite_existing: true replaces them.
    assert len(_generate(other.model_copy(update={"overwrite_existing": True}))) == _IMAGES
    assert load_generation_manifest(other)["unrecorded_images"] == 0
    assert all(recorded_generation(path).settings == generation_fingerprint(other) for path in images)


def test_recorded_images_of_other_settings_are_replaced_next_to_kept_unrecorded_ones(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = _run(tmp_path)
    _generate(cfg)
    images = _images(cfg)
    for path in images[:3]:
        _strip_settings(path, keep_inputs=False)

    other = _with_adapter_kwargs(tmp_path, width=32)
    with caplog.at_level(logging.WARNING):
        assert _generate(other) == [path.name for path in images[3:]]
    (regenerated,) = _regeneration_warnings(caplog)
    assert f"5 existing images in {generation_dir(cfg)} were generated with other settings" in regenerated
    (kept,) = _kept_warnings(caplog)
    assert f"3 existing images in {generation_dir(cfg)} are kept" in kept
    manifest = load_generation_manifest(other)
    assert manifest["complete"] is True and manifest["unrecorded_images"] == 3
    assert [(s["pending_images"], s["total_images"]) for s in manifest["sessions"]] == [(5, _IMAGES)]


def test_an_older_img_evals_image_is_generated_again_when_its_inputs_changed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """It records no settings, but it does record what it was generated from, and that is still checked."""
    cfg = _run(tmp_path)
    _generate(cfg)
    images = _images(cfg)
    for path in images:
        _strip_settings(path, keep_inputs=True)
    stale = images[2]
    with Image.open(stale) as image:
        pixels = image.convert("RGB")
    save_image_atomically(pixels, stale, GenerationRecord(inputs="0" * 64))  # the digest of another prompt

    with caplog.at_level(logging.WARNING):
        assert _generate(cfg) == [stale.name]
    (regenerated,) = _regeneration_warnings(caplog)
    assert f"1 existing images in {generation_dir(cfg)} were generated from other inputs" in regenerated
    (kept,) = _kept_warnings(caplog)
    assert f"{_IMAGES - 1} existing images in {generation_dir(cfg)} are kept" in kept
    assert recorded_generation(stale).settings == generation_fingerprint(cfg)
    assert load_generation_manifest(cfg)["unrecorded_images"] == _IMAGES - 1


def test_of_an_images_files_the_one_evaluation_scores_decides(tmp_path: Path) -> None:
    """An image can have files in several formats; evaluation scores the first of the run's format, png, jpeg, jpg,
    webp. That file decides whether the image is generated."""
    cfg = _run(tmp_path)
    gen = generation_dir(cfg)
    gen.mkdir(parents=True)
    foreign = gen / "sample-0-0.jpg"  # made elsewhere, in another format than the run's
    Image.new("RGB", (8, 8), "black").save(foreign)
    untouched = foreign.read_bytes()

    generated = _generate(cfg)
    assert len(generated) == _IMAGES - 1 and "sample-0-0.png" not in generated
    assert load_generation_manifest(cfg)["unrecorded_images"] == 1

    # With a png of other settings next to it, evaluation would score that png: it is replaced, the jpg is not.
    _generate(_with_adapter_kwargs(tmp_path, width=32).model_copy(update={"overwrite_existing": True}))
    assert (gen / "sample-0-0.png").exists()
    assert len(_generate(cfg)) == _IMAGES
    assert recorded_generation(gen / "sample-0-0.png").settings == generation_fingerprint(cfg)
    assert foreign.read_bytes() == untouched
    assert load_generation_manifest(cfg)["unrecorded_images"] == 0


def test_a_run_that_died_part_way_is_resumed_to_one_configuration(tmp_path: Path) -> None:
    first = _run(tmp_path, overwrite_existing=True)
    _generate(first)
    # Other settings, default overwrite_existing: the run dies after two batches (4 of 8 images).
    second = _with_adapter_kwargs(tmp_path, width=32).model_copy(update={"overwrite_existing": True})
    with pytest.raises(RuntimeError, match="simulated crash"):
        _generate(second, model=_Model(fail_on_batch=2))
    fingerprints = [recorded_generation(path).settings for path in _images(second)]
    assert sorted(map(fingerprints.count, set(fingerprints))) == [4, 4]  # two configurations side by side
    manifest = load_generation_manifest(second)
    assert manifest["complete"] is False and manifest["fingerprint"] == generation_fingerprint(second)

    # The documented way to resume: the same launch config with overwrite_existing: false.
    resumed = second.model_copy(update={"overwrite_existing": False})
    assert len(_generate(resumed)) == 4
    assert {recorded_generation(path).settings for path in _images(resumed)} == {generation_fingerprint(resumed)}
    manifest = load_generation_manifest(resumed)
    assert manifest["complete"] is True
    assert manifest["settings"]["adapter_kwargs"]["width"] == 32
    # The interrupted session and the one that finished its work; the first configuration's session wrote none.
    assert [(s["pending_images"], s["completed_at_utc"] is not None) for s in manifest["sessions"]] == [
        (_IMAGES, False),
        (4, True),
    ]


# ---------- the fingerprint ----------


def test_generation_fingerprint_covers_what_decides_an_image(tmp_path: Path) -> None:
    base = _run(tmp_path)
    fingerprint = generation_fingerprint(base)

    for change in _OTHER_SETTINGS.values():
        if "seed" not in change:  # the seed is recorded per image, next to the fingerprint
            assert generation_fingerprint(base.model_copy(update=change)) != fingerprint, change
    assert generation_fingerprint(base.model_copy(update={"model_path": "org/model-v2"})) != fingerprint
    for change in _SAME_IMAGES.values():
        assert generation_fingerprint(base.model_copy(update=change)) == fingerprint, change
    for change in ({"overwrite_existing": True}, {"images_per_prompt": 5}, {"output_dir": "/other"}):
        assert generation_fingerprint(base.model_copy(update=change)) == fingerprint, change
    # With an explicit adapter, model_name only names the run directory.
    named = base.model_copy(update={"adapter": "fake"})
    assert generation_fingerprint(named.model_copy(update={"model_name": "renamed"})) == fingerprint
    assert "sk-one" not in json.dumps(generation_settings(base))


def test_generation_fingerprint_does_not_change_between_versions() -> None:
    """Images written today must still be recognised by a later img_eval: the hashed form is part of the format."""
    cfg = RunConfig(
        model_name="sana",
        model_path="Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
        benchmark="drawbench",
        adapter_kwargs={"dtype": "bfloat16", "width": 1024, "height": 1024, "guidance_scale": 4.5},
    )
    assert generation_settings(cfg) == {
        "model_path": "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
        "adapter": "sana",
        "adapter_kwargs": {"dtype": "bfloat16", "width": 1024, "height": 1024, "guidance_scale": 4.5},
        "output_format": "png",
    }
    assert generation_fingerprint(cfg) == "da7badacb8d381729c9f027dc10d984e0730b2643fc8d2f1cf9852c7364cd1ad"
    record = GenerationRecord(inputs="ab" * 32, settings=generation_fingerprint(cfg), seed=3)
    assert record.encode() == f"img_eval inputs {'ab' * 32} settings {generation_fingerprint(cfg)} seed 3"
    assert GenerationRecord.decode(record.encode()) == record


_TRANSPORT = {"timeout": 120, "max_retries": 5, "retry_delay": 5.0, "max_concurrent_requests": 8}


def _api_run(adapter: str, **adapter_kwargs: Any) -> RunConfig:
    return RunConfig(
        model_name="some_api_model", model_path="image-model-1", adapter=adapter, benchmark="drawbench",
        adapter_kwargs=adapter_kwargs,
    )


@pytest.mark.parametrize("adapter", ["openai_compatible", "gemini"])
def test_an_api_adapters_transport_settings_are_not_generation_settings(adapter: str) -> None:
    """How a request is carried (timeout, retries, their delay, requests in flight) cannot change the image it
    returns, so a resumed run may change these and must not ask, and pay, for every image again."""
    base = _api_run(adapter, base_url="https://one.example/v1", **_TRANSPORT)
    fingerprint = generation_fingerprint(base)

    for change in ({"timeout": 30}, {"max_retries": 1}, {"retry_delay": 0.5}, {"max_concurrent_requests": 2}):
        assert generation_fingerprint(_api_run(adapter, **{**base.adapter_kwargs, **change})) == fingerprint, change
    assert generation_fingerprint(_api_run(adapter, base_url="https://one.example/v1")) == fingerprint
    # The manifests list what was hashed.
    assert generation_settings(base)["adapter_kwargs"] == {"base_url": "https://one.example/v1"}
    # Another endpoint can serve another model under the same name.
    assert generation_fingerprint(_api_run(adapter, base_url="https://two.example/v1", **_TRANSPORT)) != fingerprint


def test_transport_settings_are_what_the_adapter_declares(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The adapter class names them (`transport_settings`); the same names are ordinary settings of an adapter that
    does not, and an adapter of the user's own declares its own."""
    assert generation_settings(_api_run("dummy", **_TRANSPORT))["adapter_kwargs"] == _TRANSPORT
    short, long = _api_run("dummy", timeout=30), _api_run("dummy", timeout=60)
    assert generation_fingerprint(short) != generation_fingerprint(long)

    (tmp_path / "my_api_adapter.py").write_text(
        "from img_eval.models.dummy import DummyModel\n\n\n"
        "class MyApiModel(DummyModel):\n"
        "    transport_settings = frozenset({'poll_interval'})\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    mine = _api_run("my_api_adapter:MyApiModel", poll_interval=2, timeout=30)
    assert generation_settings(mine)["adapter_kwargs"] == {"timeout": 30}


# ---------- the manifests ----------


def test_generation_manifest_records_how_the_images_were_made(tmp_path: Path) -> None:
    cfg = _run(tmp_path, seed=5)
    _generate(cfg)

    manifest = json.loads(generation_manifest_file(cfg).read_text(encoding="utf-8"))
    assert generation_manifest_file(cfg) == generation_dir(cfg) / "generation_manifest.json"
    assert manifest["fingerprint"] == generation_fingerprint(cfg)
    assert manifest["settings"] == generation_settings(cfg)
    assert manifest["settings"]["adapter_kwargs"]["api_key"] == "<redacted>"
    assert manifest["seed"] == 5 and manifest["complete"] is True
    assert manifest["unrecorded_images"] == 0
    (session,) = manifest["sessions"]
    assert (session["pending_images"], session["total_images"]) == (_IMAGES, _IMAGES)
    assert (session["batch_size"], session["num_gpu"]) == (2, 1)
    assert session["started_at_utc"] <= session["completed_at_utc"]
    assert session["env"]["packages"] == {
        name: version(name) for name in ("torch", "diffusers", "transformers", "accelerate")
    }
    assert isinstance(session["env"]["gpus"], list)
    for path in _images(cfg):
        record = recorded_generation(path)
        assert record.settings == manifest["fingerprint"]
        assert record.seed == 5 + int(path.stem.rsplit("-", 1)[1])


def test_a_run_that_rewrites_every_image_replaces_the_earlier_sessions(tmp_path: Path) -> None:
    cfg = _run(tmp_path)
    _generate(cfg)
    _images(cfg)[0].unlink()
    _generate(cfg)
    assert [s["pending_images"] for s in load_generation_manifest(cfg)["sessions"]] == [_IMAGES, 1]

    _generate(cfg.model_copy(update={"overwrite_existing": True, "batch_size": 4}))
    assert [(s["pending_images"], s["batch_size"]) for s in load_generation_manifest(cfg)["sessions"]] == [(_IMAGES, 4)]


def test_run_manifest_takes_its_generation_part_from_the_generation_manifest(tmp_path: Path) -> None:
    cfg = _run(tmp_path, seed=5)
    rank0_of_4 = DistributedContext(enabled=True, world_size=4, rank=0, local_rank=0, is_main_process=True)
    _generate(cfg, distributed=rank0_of_4)
    generation = load_generation_manifest(cfg)

    # The launch file as it reads at evaluation time: batch_size was edited since the images were generated.
    edited = cfg.model_copy(update={"batch_size": 7})
    manifest = build_run_manifest(edited, generation=generation)

    model = manifest["model"]
    assert (model["batch_size"], model["num_gpu"]) == (2, 4)
    assert (model["model_path"], model["adapter"], model["output_format"], model["seed"]) == (
        "org/model",
        "fake",
        "png",
        5,
    )
    assert model["adapter_kwargs"] == {"width": 64, "diffusers_kwargs": {"lora": "style-a"}, "api_key": "<redacted>"}
    assert model["adapter_kwargs"] == generation["settings"]["adapter_kwargs"]
    assert manifest["generation"] == generation
    assert json.dumps(manifest)  # serializable

    # A bundle without a generation manifest: the launch file's settings, marked as such.
    unrecorded = build_run_manifest(edited)
    assert unrecorded["generation"] is None
    assert (unrecorded["model"]["batch_size"], unrecorded["model"]["num_gpu"]) == (7, None)


def test_evaluation_refuses_a_bundle_whose_generation_did_not_finish_with_its_settings(tmp_path: Path) -> None:
    def evaluate(cfg: RunConfig) -> None:
        unused = Factories(benchmark=lambda _run: pytest.fail("the benchmark must not be evaluated"))
        run_evaluation([cfg], factories=unused)

    cfg = _run(tmp_path)
    _generate(cfg)
    other = cfg.model_copy(update={"seed": 9})
    with pytest.raises(RuntimeError, match="does not describe a finished generation with this run's settings"):
        evaluate(other)

    begin_generation_session(cfg, pending_images=_IMAGES, total_images=_IMAGES, num_gpu=1)  # ... and it died
    with pytest.raises(RuntimeError, match="does not describe a finished generation with this run's settings"):
        evaluate(cfg)
    assert not evaluation_dir(cfg).exists()


# ---------- the same through the CLI ----------


def _write_launch(tmp_path: Path, generation: dict[str, Any], num_gpu: int = 1) -> Path:
    launch = tmp_path / "launch.yaml"
    content = {
        "generation": {"model_path": "none", "batch_size": 1, "images_per_prompt": 1, **generation},
        "general": {
            "num_gpu": num_gpu,
            "output_dir": str(tmp_path / "out"),
            "dataset_dir": str(tmp_path / "datasets"),
        },
        "evaluation": {
            "benchmark": "golden_t2i",
            "evaluator_config": {"reward_model_config": {"backend": "dummy", "config_path": "reward.yaml"}},
        },
    }
    launch.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return launch


def _bundle(tmp_path: Path, model_name: str) -> Path:
    return tmp_path / "out" / "runs" / model_name / "none" / "golden_t2i"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_cli_rerun_with_other_settings_scores_images_of_those_settings(tmp_path: Path) -> None:
    """A complete run, then another resolution and seed with overwrite_existing: false."""
    dummy = {"model_name": "dummy", "overwrite_existing": False}
    run_cli(_write_launch(tmp_path, {**dummy, "width": 64, "height": 64, "seed": 0}))
    bundle = _bundle(tmp_path, "dummy")
    images = sorted((bundle / "gen").glob("*.png"))
    assert len(images) == 4

    proc = run_cli(_write_launch(tmp_path, {**dummy, "width": 32, "height": 32, "seed": 7}))

    assert proc.stderr.count("generating them again") == 1
    assert f"4 existing images in {bundle / 'gen'} were generated with other settings" in proc.stderr
    for path in images:
        with Image.open(path) as image:
            assert image.size == (32, 32)
        assert recorded_generation(path).seed == 7
    manifest = _read(bundle / "eval_dummy" / "run_manifest.json")
    assert manifest["model"]["adapter_kwargs"] == {"width": 32, "height": 32}
    assert (manifest["model"]["seed"], manifest["model"]["batch_size"], manifest["model"]["num_gpu"]) == (7, 1, 1)
    assert manifest["generation"] == _read(bundle / "gen" / "generation_manifest.json")
    assert manifest["generation"]["complete"] is True
    assert {recorded_generation(path).settings for path in images} == {manifest["generation"]["fingerprint"]}
    assert Path(manifest["paths"]["generation_output_dir"]) == bundle / "gen"
    assert Path(manifest["paths"]["evaluation_output_dir"]) == bundle / "eval_dummy"


def test_cli_scores_images_made_elsewhere_as_they_are_and_reports_them(tmp_path: Path) -> None:
    """Images generated with another tool and put into gen/ under the names img_eval uses: the normal CLI run keeps
    them, scores them, and says in its log and manifests that nothing shows what they were generated with."""
    bundle = _bundle(tmp_path, "dummy")
    gen = bundle / "gen"
    gen.mkdir(parents=True)
    for index in range(4):
        Image.new("RGB", (16, 16), (200, 200, 200)).save(gen / f"doc-{index:06d}-0.png")
    placed = {path.name: path.read_bytes() for path in gen.iterdir()}

    proc = run_cli(_write_launch(tmp_path, {"model_name": "dummy", "overwrite_existing": False}))

    assert {path.name: path.read_bytes() for path in gen.glob("*.png")} == placed
    assert "generating them again" not in proc.stderr
    assert f"[GENERATION] 4 existing images in {gen} are kept, but they do not record the settings" in proc.stderr
    assert f"[EVALUATION] 4 of the images in {gen} do not record the settings" in proc.stderr
    assert _read(bundle / "eval_dummy" / "summary.json")["overall_score"] == pytest.approx(200 / 255, abs=1e-6)
    generation = _read(gen / "generation_manifest.json")
    assert generation["complete"] is True and generation["unrecorded_images"] == 4
    assert generation["sessions"] == []
    manifest = _read(bundle / "eval_dummy" / "run_manifest.json")
    assert manifest["generation"] == generation
    assert (manifest["model"]["batch_size"], manifest["model"]["num_gpu"]) == (None, None)


_SHADE_MODEL = '''
import os

from PIL import Image

from img_eval.inference.base import BaseImageModel


class ShadeModel(BaseImageModel):
    """Grey images of `shade`. Fails after FINGERPRINT_TEST_FAIL_AFTER images: an environment variable, so that a
    crash is not a changed setting."""

    def __init__(self, model_name, model_path, shade=128):
        super().__init__(model_name, model_path)
        self.shade, self.count = int(shade), 0
        self.fail_after = int(os.environ.get("FINGERPRINT_TEST_FAIL_AFTER", "-1"))

    def generate(self, requests):
        images = []
        for _ in requests:
            if 0 <= self.fail_after <= self.count:
                raise RuntimeError("simulated crash")
            self.count += 1
            images.append(Image.new("RGB", (16, 16), (self.shade,) * 3))
        return images
'''


def test_cli_run_that_died_part_way_is_resumed_and_scored_as_one_configuration(tmp_path: Path) -> None:
    """Setting A completes; setting B (default overwrite) dies after 2 of 4 images; B is resumed."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "shade_model.py").write_text(_SHADE_MODEL, encoding="utf-8")
    env = {"PYTHONPATH": os.pathsep.join(filter(None, [str(pkg), os.environ.get("PYTHONPATH")]))}
    shade = {"model_name": "shade", "adapter": "shade_model:ShadeModel"}
    bundle = _bundle(tmp_path, "shade")

    run_cli(_write_launch(tmp_path, {**shade, "shade": 200}), env)
    assert _read(bundle / "eval_dummy" / "summary.json")["overall_score"] == pytest.approx(200 / 255, abs=1e-6)

    launch = _write_launch(tmp_path, {**shade, "shade": 20})
    proc = run_cli(launch, {**env, "FINGERPRINT_TEST_FAIL_AFTER": "2"}, expect_success=False)
    assert proc.returncode == 1 and "simulated crash" in proc.stderr
    assert _read(bundle / "gen" / "generation_manifest.json")["complete"] is False

    proc = run_cli(_write_launch(tmp_path, {**shade, "shade": 20, "overwrite_existing": False}), env)

    assert f"2 existing images in {bundle / 'gen'} were generated with other settings" in proc.stderr
    for path in (bundle / "gen").glob("*.png"):
        with Image.open(path) as image:
            assert image.getpixel((0, 0)) == (20, 20, 20)
    # Not the mean over two configurations (0.43), and the manifest names the one that was scored.
    assert _read(bundle / "eval_dummy" / "summary.json")["overall_score"] == pytest.approx(20 / 255, abs=1e-6)
    manifest = _read(bundle / "eval_dummy" / "run_manifest.json")
    assert manifest["model"]["adapter_kwargs"] == {"shade": 20}
    assert manifest["generation"]["complete"] is True
    assert [session["pending_images"] for session in manifest["generation"]["sessions"]] == [4, 2]


_MULTI_GPU_DRIVER = '''
import os
import sys

from img_eval import cli
from img_eval.config import load_launch_config
from img_eval.utils.logging import setup_logging


def relaunch_in_process(phase, runs, launch, log_level, done_dir):
    print(f"RELAUNCH {phase}")
    os.environ["IMG_EVAL_INTERNAL_DONE_DIR"] = str(done_dir)
    try:
        cli._run_worker(launch, phase, ",".join(run.benchmark for run in runs))
    finally:
        os.environ.pop("IMG_EVAL_INTERNAL_DONE_DIR", None)


cli._relaunch = relaunch_in_process
setup_logging("INFO")
sys.exit(1 if cli._run_launch(load_launch_config(sys.argv[1]), "INFO") else 0)
'''


def test_multi_gpu_parent_launches_generation_for_images_of_other_settings(tmp_path: Path) -> None:
    """With num_gpu > 1 the parent decides from its own check whether generation workers are launched at all. The
    real `_run_launch` runs here, with the Accelerate workers stood in for in-process (`_run_worker`)."""
    (tmp_path / "driver.py").write_text(_MULTI_GPU_DRIVER, encoding="utf-8")

    def run(width: int) -> subprocess.CompletedProcess[str]:
        launch = _write_launch(
            tmp_path, {"model_name": "dummy", "overwrite_existing": False, "width": width}, num_gpu=2
        )
        env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_INTERNAL_")}
        env.update(
            {
                "IMG_EVAL_BENCHMARK_PATHS": str(GOLDEN_DIR / "benchmarks"),
                "CUDA_VISIBLE_DEVICES": "",
                "HF_DATASETS_OFFLINE": "1",
                "HF_HUB_OFFLINE": "1",
            }
        )
        proc = subprocess.run(
            [sys.executable, str(tmp_path / "driver.py"), str(launch)],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert proc.returncode == 0, proc.stderr[-4000:]
        return proc

    run(width=64)
    gen = _bundle(tmp_path, "dummy") / "gen"

    proc = run(width=32)
    assert "RELAUNCH generation" in proc.stdout
    assert f"4 existing images in {gen} were generated with other settings" in proc.stderr
    for path in gen.glob("*.png"):
        with Image.open(path) as image:
            assert image.width == 32

    kept = {path: path.stat().st_mtime_ns for path in gen.iterdir()}
    proc = run(width=32)
    assert "RELAUNCH generation" not in proc.stdout
    assert "All images already exist; skipping Accelerate launch" in proc.stderr
    assert {path: path.stat().st_mtime_ns for path in gen.iterdir()} == kept
    manifest = _read(gen.parent / "eval_dummy" / "run_manifest.json")
    assert manifest["model"]["adapter_kwargs"] == {"width": 32}
    assert manifest["generation"]["complete"] is True
