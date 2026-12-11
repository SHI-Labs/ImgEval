"""Opt-in: `img_eval check-benchmark` passes for every built-in benchmark without an option.

The command answers a benchmark's judge requests with a canned reply. Its default reply starts with reasoning, as a
thinking judge's does; a request that asks for logprobs (GenEval2, LPD-Bench: they score the first reply token)
gets an answer token instead, so that no benchmark needs `--reply` to be checked.

Needs the datasets in a local HF cache, like the other `benchmark_data` tests:
    IMG_EVAL_TEST_DATASET_DIR=/path/to/cache pytest -m benchmark_data
"""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import DATASET_DIR, NEEDS_BENCHMARK_DATA, REPO_ROOT, builtin_benchmarks

pytestmark = NEEDS_BENCHMARK_DATA

_TOKEN_SCORED = {"geneval2", "lpdbench"}  # their requests ask for logprobs


def _check(benchmark: str) -> str | None:
    """Run the command on one benchmark with no option; what is wrong with the outcome, or None."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_")}
    env.update({
        "CUDA_VISIBLE_DEVICES": "", "HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_CACHE": str(Path(DATASET_DIR).resolve()),  # where the command looks without --dataset-dir
    })
    command = [sys.executable, "-m", "img_eval.cli", "check-benchmark", benchmark]
    proc = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=900)
    if get_benchmark_spec(benchmark).process_request is None:  # scored by reward models only
        expected = "it is checked with the dummy reward model"
    elif benchmark in _TOKEN_SCORED:
        expected = "(canned reply: 'Yes', the answer a request for logprobs gets)"
    else:
        expected = "(canned reply: '<think>checked</think> 3')"
    if proc.returncode == 0 and f"check-benchmark {benchmark}: OK" in proc.stdout and expected in proc.stdout:
        return None
    return f"{benchmark}: exit {proc.returncode}\n{proc.stdout[-1500:]}\n{proc.stderr[-2500:]}"


def test_check_benchmark_passes_for_every_builtin_benchmark_without_an_option() -> None:
    benchmarks = builtin_benchmarks()
    with ThreadPoolExecutor(max_workers=6) as pool:  # each check is a process of its own
        problems = [problem for problem in pool.map(_check, benchmarks) if problem is not None]
    assert not problems, "\n\n".join(problems)
