"""`img_eval check-benchmark` runs a contributor's benchmark on CPU and pinpoints a broken hook."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.golden_support import GOLDEN_DIR, REPO_ROOT


def _check(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_")}
    env.update({"CUDA_VISIBLE_DEVICES": "", "HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"})
    command = [sys.executable, "-m", "img_eval.cli", "check-benchmark", *args, "--dataset-dir", str(tmp_path / "ds")]
    return subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)


def _copy_benchmark(tmp_path: Path, name: str) -> Path:
    target = tmp_path / name
    shutil.copytree(GOLDEN_DIR / "benchmarks" / "golden_edit", target)
    yaml_path = target / "benchmark.yaml"
    yaml_path.write_text(
        "\n".join(
            f"benchmark: {name}" if line.startswith("benchmark:") else line
            for line in yaml_path.read_text(encoding="utf-8").splitlines()
        )
        + "\n",
        encoding="utf-8",
    )
    return target


def test_check_benchmark_runs_a_benchmark_directory_with_judge_and_reward(tmp_path: Path) -> None:
    benchmark = _copy_benchmark(tmp_path, "my_edit_bench")

    judged = _check(tmp_path, str(benchmark), "--reply", "4")
    assert judged.returncode == 0, judged.stderr[-3000:]
    assert "check-benchmark my_edit_bench: OK" in judged.stdout
    assert "judge requests: 3 (canned reply: '4')" in judged.stdout
    assert "first request: 2 image(s)" in judged.stdout  # source and edited image
    assert '"overall_score": 4.0' in judged.stdout

    rewarded = _check(tmp_path, str(benchmark), "--reward", "--limit", "2")
    assert rewarded.returncode == 0, rewarded.stderr[-3000:]
    assert "generated images: 2" in rewarded.stdout and "judge requests" not in rewarded.stdout


def test_check_benchmark_checks_a_reward_only_benchmark_with_the_reward_model(tmp_path: Path) -> None:
    """A benchmark without judge hooks is scored by a reward model; verify check-benchmark tests it with --reward."""
    benchmark = _copy_benchmark(tmp_path, "my_reward_bench")
    yaml_path = benchmark / "benchmark.yaml"
    yaml_path.write_text(
        "\n".join(line for line in yaml_path.read_text(encoding="utf-8").splitlines()
                  if not line.startswith(("process_request:", "process_results:", "aggregate_results:"))) + "\n",
        encoding="utf-8",
    )

    checked = _check(tmp_path, str(benchmark), "--limit", "2")
    assert checked.returncode == 0, checked.stderr[-3000:]
    assert "checked with the dummy reward model" in checked.stdout
    assert "check-benchmark my_reward_bench: OK" in checked.stdout and "judge requests" not in checked.stdout


def test_check_benchmark_names_the_broken_hook_and_a_taken_name(tmp_path: Path) -> None:
    benchmark = _copy_benchmark(tmp_path, "my_broken_bench")
    utils = benchmark / "utils.py"
    utils.write_text(utils.read_text(encoding="utf-8").replace('doc["instruction"]', 'doc["edit_prompt"]'), "utf-8")
    broken = _check(tmp_path, str(benchmark))
    assert broken.returncode == 1
    assert "hook: doc_to_generation_plan" in broken.stderr
    assert f"{utils}:" in broken.stderr
    assert "Root cause: KeyError: 'edit_prompt'" in broken.stderr

    taken = _copy_benchmark(tmp_path, "drawbench")
    collision = _check(tmp_path, str(taken))
    assert collision.returncode == 1
    assert "is already used by" in collision.stderr


def test_check_benchmark_loads_a_utils_module_with_a_dataclass(tmp_path: Path) -> None:
    """A benchmark's utils.py is imported like a module (dataclasses need it in sys.modules)."""
    benchmark = _copy_benchmark(tmp_path, "my_dataclass_bench")
    utils = benchmark / "utils.py"
    source = utils.read_text(encoding="utf-8")
    # As docs/benchmarks.md asks; with it, dataclasses looks the module up in sys.modules to read the annotations.
    assert "from __future__ import annotations\n" in source
    utils.write_text(
        source.replace(
            "from __future__ import annotations\n",
            "from __future__ import annotations\n\nfrom dataclasses import dataclass\n\n\n"
            "@dataclass\nclass Rubric:\n    weight: float = 1.0\n",
            1,
        ),
        encoding="utf-8",
    )

    checked = _check(tmp_path, str(benchmark), "--reward", "--limit", "1")
    assert checked.returncode == 0, checked.stderr[-3000:]
    assert "check-benchmark my_dataclass_bench: OK" in checked.stdout


@pytest.mark.parametrize("variable", ["HF_DATASETS_CACHE", "HF_HOME"])
def test_check_benchmark_finds_the_dataset_cache_where_a_run_does(tmp_path: Path, variable: str) -> None:
    """Without --dataset-dir, check-benchmark resolves dataset caches respecting HF_DATASETS_CACHE and HF_HOME
    environment variables."""
    benchmark = _copy_benchmark(tmp_path, "my_cached_bench")
    cache, home = tmp_path / "big_disk", tmp_path / "home"
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("IMG_EVAL_") and key not in ("HF_DATASETS_CACHE", "HF_HOME", "XDG_CACHE_HOME")
    }
    env.update({"CUDA_VISIBLE_DEVICES": "", "HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "HOME": str(home),
                variable: str(cache)})
    command = [sys.executable, "-m", "img_eval.cli", "check-benchmark", str(benchmark), "--reward", "--limit", "1"]
    checked = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)

    assert checked.returncode == 0, checked.stderr[-3000:]
    datasets_cache = cache if variable == "HF_DATASETS_CACHE" else cache / "datasets"
    assert datasets_cache.is_dir() and any(datasets_cache.iterdir())
    assert not (home / ".cache" / "huggingface" / "datasets").exists()
