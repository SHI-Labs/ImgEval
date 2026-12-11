"""Golden end-to-end runs of the real `img_eval` CLI on CPU.

Each test launches `python -m img_eval.cli <launch.yaml>` in a subprocess, exactly like a user, with the built-in
`dummy` model, the `dummy` reward backend, or a fake OpenAI-compatible judge server, over three fixture benchmarks
(text-to-image, single-turn edit, multi-turn edit) in one multi-benchmark config. The run bundles are reduced to a
snapshot (file layout, image pixel hashes, results.jsonl, summary.json, run_manifest keys) and compared with
`tests/golden/expected/*.json`, so core refactors must keep user-visible behaviour identical. The judge run also
includes `golden_probe`, whose hooks record what the framework passes them (the benchmark hook contract), and checks
that the whole multi-benchmark run loads the model once and starts the judge once.

After an intentional behaviour change, regenerate the snapshots and review the diff:
    IMG_EVAL_UPDATE_GOLDEN=1 pytest tests/test_golden_runs_e2e.py
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.golden_support import (
    BENCHMARKS,
    FakeJudge,
    assert_matches_golden,
    fake_judge_server,
    run_cli,
    snapshot_bundles,
    write_launch,
)


@pytest.fixture
def fake_judge() -> Iterator[FakeJudge]:
    with fake_judge_server() as judge:
        yield judge


def test_golden_reward_run_and_resume(tmp_path: Path) -> None:
    launch = write_launch(
        tmp_path,
        ["    reward_model_config:", "      backend: dummy", "      config_path: reward.yaml"],
    )
    run_cli(launch)
    snapshot = snapshot_bundles(tmp_path)
    assert_matches_golden("reward", snapshot)

    images = sorted((tmp_path / "out" / "runs").rglob("*.png"))
    mtimes = {path: path.stat().st_mtime_ns for path in images}
    run_cli(launch)
    assert {path: path.stat().st_mtime_ns for path in images} == mtimes, "resume run regenerated existing images"
    assert snapshot_bundles(tmp_path) == snapshot


def test_golden_judge_run(tmp_path: Path, fake_judge: FakeJudge) -> None:
    judge_config = fake_judge.write_config(tmp_path / "judge_fake.yaml", batch_size=4)
    launch = write_launch(
        tmp_path,
        ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
        benchmarks=f"{BENCHMARKS}, golden_probe",
    )
    probe_log = tmp_path / "probe.jsonl"
    proc = run_cli(launch, {"GOLDEN_PROBE_LOG": str(probe_log)})
    # One session for the four benchmarks: the model is loaded once and the judge is started once.
    assert proc.stderr.count("[GENERATION] Loading model") == 1
    assert proc.stderr.count("[EVALUATION] Initializing judge") == 1
    assert_matches_golden("judge", snapshot_bundles(tmp_path))
    assert_matches_golden("judge_requests", fake_judge.request_snapshot())

    calls = {line for line in probe_log.read_text(encoding="utf-8").splitlines() if line.strip()}
    hook_contract = sorted((json.loads(call) for call in calls), key=lambda call: json.dumps(call, sort_keys=True))
    assert_matches_golden("hook_contract", hook_contract)
