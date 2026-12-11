from __future__ import annotations

import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import pytest

from img_eval.benchmarks.manager import get_benchmark_spec
from img_eval.cli_paths import evaluation_dir, generation_dir
from img_eval.config import RunConfig, load_launch_config
from img_eval.utils.run_manifest import build_run_manifest
from tests.golden_support import REPO_ROOT


def test_run_manifest_records_the_checkout_git_sha() -> None:
    proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.skip("tests are not running from a git checkout")

    launch_cfg = load_launch_config(REPO_ROOT / "configs" / "models" / "sana.yaml")
    manifest = build_run_manifest(launch_cfg.runs[0])

    assert manifest["git"]["sha"] == proc.stdout.strip()


def test_run_manifest_redacts_adapter_credentials() -> None:
    """Run directories get shared; credentials in the generation section must not reach run_manifest.json."""
    run = RunConfig(
        model_name="gpt_image",
        model_path="gpt-image-1",
        adapter="openai_compatible",
        benchmark="drawbench",
        adapter_kwargs={
            "api_key": "sk-FAKE-SECRET",
            "width": 1024,
            "pipeline_load_kwargs": {"token": "hf_FAKE_TOKEN"},
            "extra_body": {"headers": {"Authorization": "Bearer FAKE-BEARER", "X-Api-Key": "FAKE-HEADER-KEY"}},
        },
    )
    manifest = build_run_manifest(run)
    text = json.dumps(manifest)
    for secret in ("sk-FAKE-SECRET", "hf_FAKE_TOKEN", "FAKE-BEARER", "FAKE-HEADER-KEY"):
        assert secret not in text
    # One key holds every adapter setting, as the generation manifest's settings do.
    kwargs = manifest["model"]["adapter_kwargs"]
    assert kwargs["api_key"] == kwargs["pipeline_load_kwargs"]["token"] == "<redacted>"
    assert kwargs["width"] == 1024 and sorted(kwargs) == ["api_key", "extra_body", "pipeline_load_kwargs", "width"]
    assert "model_init_kwargs" not in manifest["model"] and "model_kwargs" not in manifest["model"]


def test_run_manifest_names_the_run_bundle_directories(tmp_path: Path) -> None:
    """`paths` holds the run bundle's directories, `<output_dir>/runs/<model>/<variant>/<benchmark>/gen` and
    `.../eval`, where the run writes."""
    run = RunConfig(
        model_name="dummy",
        model_path="org/some-model",
        benchmark="drawbench",
        output_dir=str(tmp_path / "out"),
    )
    manifest = build_run_manifest(run)
    paths = manifest["paths"]

    # The dataset a score rests on: the benchmark's own, at the revision its benchmark.yaml pins.
    dataset = manifest["benchmark"]["dataset"]
    spec = get_benchmark_spec("drawbench").dataset
    assert dataset == {"path": spec.path, "name": spec.name, "split": spec.split, "revision": spec.kwargs["revision"]}
    assert len(dataset["revision"]) == 40

    bundle = tmp_path / "out" / "runs" / "dummy" / "some-model" / "drawbench"
    assert paths["generation_output_dir"] == str(generation_dir(run)) == str(bundle / "gen")
    assert paths["evaluation_output_dir"] == str(evaluation_dir(run)) == str(bundle / "eval")


def test_run_manifest_records_library_versions_gpus_and_process_count() -> None:
    """What a score can depend on besides the settings: the libraries, the GPUs, the processes that scored."""
    run = RunConfig(model_name="dummy", model_path="none", benchmark="drawbench")
    env = build_run_manifest(run, num_processes=3)["env"]

    assert env["packages"] == {name: version(name) for name in ("torch", "diffusers", "transformers", "accelerate")}
    assert isinstance(env["gpus"], list) and all(isinstance(name, str) for name in env["gpus"])
    assert env["num_processes"] == 3
    assert build_run_manifest(run)["env"]["num_processes"] == 1


def test_run_manifest_records_the_vllm_version_for_a_locally_served_judge(tmp_path: Path) -> None:
    def judged_by(config: str) -> RunConfig:
        launch = tmp_path / f"{config}.launch.yaml"
        launch.write_text(
            "generation:\n  model_name: dummy\n  model_path: none\n"
            "evaluation:\n  benchmark: wise\n  evaluator_config:\n    mllm_as_judge_config:\n"
            f"      config_path: {config}\n",
            encoding="utf-8",
        )
        (run,) = load_launch_config(launch, config_root=REPO_ROOT / "configs").runs
        return run

    # None when vLLM is not installed (as in CI), its version otherwise; a remote judge does not run it at all.
    assert "vllm" in build_run_manifest(judged_by("judge_local.yaml"))["env"]["packages"]
    assert "vllm" not in build_run_manifest(judged_by("judge_shared.yaml"))["env"]["packages"]


def test_run_manifest_names_the_gpus_torch_sees(monkeypatch: pytest.MonkeyPatch) -> None:
    """CI has no GPU, so `torch.cuda` is stood in for: the names are its devices', in its order."""
    import torch

    names = ["NVIDIA A100-SXM4-80GB", "NVIDIA H100 80GB HBM3"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(names))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: names[index])
    run = RunConfig(model_name="dummy", model_path="none", benchmark="drawbench")
    assert build_run_manifest(run)["env"]["gpus"] == names

    def broken_driver(index: int) -> str:
        raise RuntimeError("CUDA driver error")

    # A manifest is still written when the devices cannot be queried.
    monkeypatch.setattr(torch.cuda, "get_device_name", broken_driver)
    assert build_run_manifest(run)["env"]["gpus"] == []
