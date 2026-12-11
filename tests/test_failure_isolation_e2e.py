"""When one benchmark of a launch fails, the others still finish, are reported as finished, and the failed one
keeps nothing alive; evaluation files are never left half-written.

A driver runs the real `_run_launch` with a model that cannot edit, on a text-to-image and an edit benchmark. With
`num_gpu: 2` the Accelerate workers are stood in for in-process (`_run_worker`, as `accelerate launch` would run it).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from img_eval.utils.io import dump_json
from tests.golden_support import GOLDEN_DIR, REPO_ROOT

_MODEL = '''
import weakref

from PIL import Image

from img_eval.inference.base import BaseImageModel

INSTANCES = []


class TextOnlyModel(BaseImageModel):
    def __init__(self, model_name, model_path, **kwargs):
        super().__init__(model_name, model_path)
        INSTANCES.append(weakref.ref(self))

    def generate(self, requests):
        if any(request.conditioning_images for request in requests):
            raise RuntimeError("this model cannot edit")
        return [Image.new("RGB", (16, 16), (90, 90, 90)) for _ in requests]
'''

_DRIVER = '''
import gc
import json
import os
import sys

import text_only_model
from img_eval import cli
from img_eval.config import load_launch_config


def relaunch_in_process(phase, runs, launch, log_level, done_dir=None):
    if done_dir is not None:
        os.environ["IMG_EVAL_INTERNAL_DONE_DIR"] = str(done_dir)
    try:
        cli._run_worker(launch, phase, ",".join(run.benchmark for run in runs))
    except Exception as exc:
        raise RuntimeError(f"Accelerate {phase} failed") from exc
    finally:
        os.environ.pop("IMG_EVAL_INTERNAL_DONE_DIR", None)


cli._relaunch = relaunch_in_process
failures = cli._run_launch(load_launch_config(sys.argv[1]), "INFO")
gc.collect()
alive = sum(ref() is not None for ref in text_only_model.INSTANCES)
print(json.dumps({"failures": {name: str(why) for name, why in failures.items()}, "models_alive": alive}))
'''


def _run(tmp_path: Path, num_gpu: int) -> dict:
    (tmp_path / "text_only_model.py").write_text(_MODEL, encoding="utf-8")
    (tmp_path / "driver.py").write_text(_DRIVER, encoding="utf-8")
    launch = tmp_path / "launch.yaml"
    launch.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: text_only",
                "  model_path: none",
                "  adapter: text_only_model:TextOnlyModel",
                "  overwrite_existing: true",
                "general:",
                f"  num_gpu: {num_gpu}",
                f"  output_dir: {tmp_path / 'out'}",
                f"  dataset_dir: {tmp_path / 'datasets'}",
                "evaluation:",
                "  benchmark: golden_t2i, golden_edit",
                "  evaluator_config:",
                "    reward_model_config: {backend: dummy, config_path: reward.yaml}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_INTERNAL_")}
    env.update(
        {
            "IMG_EVAL_BENCHMARK_PATHS": str(GOLDEN_DIR / "benchmarks"),
            "PYTHONPATH": str(tmp_path),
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
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _summary(tmp_path: Path, benchmark: str) -> Path:
    return tmp_path / "out" / "runs" / "text_only" / "none" / benchmark / "eval_dummy" / "summary.json"


def test_a_failed_benchmark_does_not_fail_the_one_the_workers_finished(tmp_path: Path) -> None:
    """Workers stop at the first failing benchmark; benchmarks completed prior to failure are preserved as done."""
    result = _run(tmp_path, num_gpu=2)

    assert sorted(result["failures"]) == ["golden_edit"]
    assert result["failures"]["golden_edit"] == "RuntimeError: Accelerate generation failed"
    assert json.loads(_summary(tmp_path, "golden_t2i").read_text(encoding="utf-8"))["num_missing_images"] == 0


def test_a_failed_benchmark_releases_the_model(tmp_path: Path) -> None:
    """A failed benchmark releases model references rather than keeping them alive in exception tracebacks."""
    result = _run(tmp_path, num_gpu=1)

    assert sorted(result["failures"]) == ["golden_edit"]
    assert "this model cannot edit" in result["failures"]["golden_edit"]
    assert result["models_alive"] == 0
    assert _summary(tmp_path, "golden_t2i").is_file()


def test_evaluation_files_are_replaced_whole(tmp_path: Path) -> None:
    """A write that fails part-way (a full disk, a killed process) leaves the previous file, not a truncated one."""
    path = tmp_path / "summary.json"
    dump_json(path, {"overall_score": 0.5})
    with pytest.raises(TypeError):
        dump_json(path, {"overall_score": 0.7, "bad": object()})
    assert json.loads(path.read_text(encoding="utf-8")) == {"overall_score": 0.5}
    assert [entry.name for entry in tmp_path.iterdir()] == ["summary.json"]


def test_workers_wait_hours_not_minutes_for_a_slow_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """The distributed process group uses a generous timeout (IMG_EVAL_DIST_TIMEOUT_S, default 3 hours)
    so fast workers do not time out waiting for slower workers at barriers."""
    import datetime

    import accelerate

    from img_eval.utils import distributed

    created: list[dict[str, object]] = []

    class FakeState:
        num_processes, process_index, local_process_index, is_main_process = 2, 0, 0, True

        def __init__(self, **kwargs: object) -> None:
            created.append(kwargs)

    monkeypatch.setattr(accelerate, "PartialState", FakeState)
    distributed.get_distributed_context()
    monkeypatch.setenv("IMG_EVAL_DIST_TIMEOUT_S", "60")
    distributed.get_distributed_context()
    assert created == [{"timeout": datetime.timedelta(hours=3)}, {"timeout": datetime.timedelta(seconds=60)}]
