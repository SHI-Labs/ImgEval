"""Opt-in golden runs over every built-in benchmark with its real dataset (CPU, `dummy` model, first 3 docs).

Pins each benchmark's generation plan (sample ids, prompts, conditioning images via output pixel hashes), its
judge requests and result parsing (fake judge), and its reward aggregation (`dummy` reward), so refactors of
dataset loading and the benchmark framework can be checked against real data.

Needs every built-in benchmark's dataset in a local HF cache, e.g. one warmed by running each benchmark once:
    IMG_EVAL_TEST_DATASET_DIR=/path/to/cache pytest -m benchmark_data
Skipped when the variable is unset (CI). Regenerate with IMG_EVAL_UPDATE_GOLDEN=1 after intentional changes.
"""

from __future__ import annotations

from pathlib import Path

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import (
    DATASET_DIR,
    NEEDS_BENCHMARK_DATA,
    assert_matches_golden,
    builtin_benchmarks,
    fake_judge_server,
    run_cli,
    snapshot_bundles,
    write_launch,
)

DATASET_LIMIT = 3

pytestmark = NEEDS_BENCHMARK_DATA


def test_builtin_benchmarks_reward(tmp_path: Path) -> None:
    dataset_dir = Path(DATASET_DIR).resolve()
    launch = write_launch(
        tmp_path,
        ["    reward_model_config:", "      backend: dummy", "      config_path: reward.yaml"],
        benchmarks=", ".join(builtin_benchmarks()),
        images_per_prompt=1,
        dataset_dir=dataset_dir,
        dataset_limit=DATASET_LIMIT,
    )
    run_cli(launch, timeout=3600)
    assert_matches_golden("builtin_reward", snapshot_bundles(tmp_path, dataset_dir=dataset_dir))


def test_builtin_benchmarks_judge(tmp_path: Path) -> None:
    dataset_dir = Path(DATASET_DIR).resolve()
    judged = [name for name in builtin_benchmarks() if get_benchmark_spec(name).process_request is not None]
    with fake_judge_server() as judge:
        judge_config = judge.write_config(tmp_path / "judge_fake.yaml")
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks=", ".join(judged),
            images_per_prompt=1,
            dataset_dir=dataset_dir,
            dataset_limit=DATASET_LIMIT,
        )
        run_cli(launch, timeout=3600)
        requests = judge.request_snapshot()
    assert_matches_golden("builtin_judge", snapshot_bundles(tmp_path, dataset_dir=dataset_dir))
    assert_matches_golden("builtin_judge_requests", requests)
