"""Run-bundle layout: every path comes from `img_eval.cli_paths` (the golden runs check the files inside)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from img_eval.cli_paths import evaluation_dir, generation_dir, log_file, run_bundle_dir, summary_file
from img_eval.config import load_launch_config
from tests.golden_support import CONFIG_ROOT, REPO_ROOT, run_cli, write_launch


def _launch(
    tmp_path: Path,
    evaluator: list[str],
    output_dir: str | None = None,
    model_path: str = "black-forest-labs/FLUX.2-klein-4B/",
) -> Path:
    launch_path = tmp_path / "launch.yaml"
    launch_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                f"  model_path: {model_path}",
                *(["general:", f"  output_dir: {output_dir}"] if output_dir else []),
                "evaluation:",
                "  benchmark: wise",
                "  evaluator_config:",
                *evaluator,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return launch_path


JUDGE = ["    mllm_as_judge_config:", "      config_path: judge_shared.yaml"]
REWARD = ["    reward_model_config:", "      backend: clipscore", "      config_path: reward.yaml"]


def test_run_bundle_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (run,) = load_launch_config(_launch(tmp_path, JUDGE), config_root=CONFIG_ROOT).runs
    assert run.model_path == "black-forest-labs/FLUX.2-klein-4B/"
    bundle = tmp_path / "outputs" / "runs" / "flux" / "flux.2-klein-4b" / "wise"
    assert run_bundle_dir(run) == bundle
    assert generation_dir(run) == bundle / "gen"
    assert evaluation_dir(run) == bundle / "eval"
    assert summary_file(run) == bundle / "eval" / "summary.json"
    assert log_file(run) == bundle / "run.log"

    output_dir = tmp_path / "elsewhere"
    launch = _launch(tmp_path, REWARD, output_dir=str(output_dir))
    (run,) = load_launch_config(launch, config_root=CONFIG_ROOT).runs
    assert evaluation_dir(run) == output_dir / "runs" / "flux" / "flux.2-klein-4b" / "wise" / "eval_clipscore"

    # A local model_path under ~ reaches the adapter expanded (a Hub id, above, is passed as written).
    launch = _launch(tmp_path, JUDGE, model_path="~/ckpts/run-a/final")
    (run,) = load_launch_config(launch, config_root=CONFIG_ROOT).runs
    assert run.model_path == str(Path.home() / "ckpts" / "run-a" / "final")


_CHDIR_ADAPTER = '''
from __future__ import annotations

import os

from PIL import Image

from img_eval.inference.base import BaseImageModel


class ChdirModel(BaseImageModel):
    """Changes the working directory while it loads, as some vendored repo code does."""

    def __init__(self, model_name, model_path, **kwargs):
        super().__init__(model_name, model_path)
        os.chdir(os.environ["CHDIR_TARGET"])

    def generate(self, requests):
        return [Image.new("RGB", (32, 32), (200, 10, 10)) for _ in requests]
'''


def test_relative_output_dir_survives_an_adapter_that_changes_directory(tmp_path: Path) -> None:
    """Relative `output_dir`/`dataset_dir` are resolved when the launch file loads, so evaluation reads the images
    generation wrote even after the adapter moved the working directory."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "chdir_model.py").write_text(_CHDIR_ADAPTER, encoding="utf-8")
    work, elsewhere = tmp_path / "work", tmp_path / "elsewhere"
    work.mkdir()
    elsewhere.mkdir()
    launch = work / "launch.yaml"
    launch.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: chdir_model",
                "  model_path: none",
                "  adapter: chdir_model:ChdirModel",
                "  batch_size: 2",
                "general:",
                "  output_dir: outputs",
                "  dataset_dir: datasets",
                "evaluation:",
                "  benchmark: golden_t2i",
                "  evaluator_config:",
                "    reward_model_config:",
                "      backend: dummy",
                f"      config_path: {REPO_ROOT / 'configs' / 'eval' / 'reward.yaml'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    run_cli(launch, {"PYTHONPATH": str(tmp_path / "pkg"), "CHDIR_TARGET": str(elsewhere)}, cwd=work)

    bundle = work / "outputs" / "runs" / "chdir_model" / "none" / "golden_t2i"
    summary = json.loads((bundle / "eval_dummy" / "summary.json").read_text(encoding="utf-8"))
    assert summary["num_missing_images"] == 0
    assert summary["num_evaluated"] == summary["num_expected_samples"] > 0
    assert sorted(path.name for path in elsewhere.iterdir()) == []


def test_evaluation_fails_when_no_generated_image_is_found(tmp_path: Path) -> None:
    """Evaluation fails when no generated images are found in the run directory."""
    launch = write_launch(
        tmp_path,
        ["    reward_model_config:", "      backend: dummy", "      config_path: reward.yaml"],
        benchmarks="golden_t2i",
    )
    proc = run_cli(launch, {"IMG_EVAL_INTERNAL_PHASE": "evaluation"}, expect_success=False)

    assert proc.returncode == 1
    assert "None of the 4 docs of golden_t2i has its generated images" in proc.stderr
    assert not list((tmp_path / "out").rglob("summary.json"))


def test_a_run_directory_holds_one_model_path(tmp_path: Path) -> None:
    """A run directory is dedicated to a single model path, preventing distinct checkpoints from colliding."""
    evaluator = ["    reward_model_config:", "      backend: dummy", "      config_path: reward.yaml"]
    run_cli(write_launch(tmp_path, evaluator, benchmarks="golden_t2i", model_path="ckpt/run_a/final"))
    bundle = tmp_path / "out" / "runs" / "dummy" / "final" / "golden_t2i"
    assert json.loads((bundle / "model.json").read_text(encoding="utf-8"))["model_path"] == "ckpt/run_a/final"
    images = {path: path.stat().st_mtime_ns for path in (bundle / "gen").iterdir()}

    launch = write_launch(tmp_path, evaluator, benchmarks="golden_t2i", model_path="ckpt/run_b/final")
    proc = run_cli(launch, expect_success=False)
    assert proc.returncode == 1
    assert "holds the outputs of model_path='ckpt/run_a/final', not 'ckpt/run_b/final'" in proc.stderr
    assert {path: path.stat().st_mtime_ns for path in (bundle / "gen").iterdir()} == images
