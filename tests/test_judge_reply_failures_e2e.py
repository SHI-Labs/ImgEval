"""A judge reply that breaks a benchmark's `process_results` costs that doc, not the whole benchmark.

A plugin benchmark's hook raises on a reply that is not a number (one doc gets "N/A" from the fake judge) and on a
doc with a field left empty. `img_eval` leaves those docs out, records why, and scores the rest; if every doc fails, the
hook is broken and the benchmark fails; `check-benchmark` reports any such doc as a failure.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tests.golden_support import GOLDEN_DIR, REPO_ROOT, ChatServer, chat_server, run_cli, write_launch

_UTILS = '''
from __future__ import annotations


def doc_to_generation_plan(doc):
    return [{"prompt": doc["prompt"]}]


def process_request(doc, image_paths):
    return {"messages": [{"role": "user", "content": [
        {"type": "image_path", "image_path": image_paths[0]},
        {"type": "text", "text": f"Rate 1-5: {doc['prompt']}"},
    ]}]}


def process_results(doc, results):
    return {"overall_score": float(str(results[0]).split()[-1]) * doc["weight"]}


def aggregate_results(results):
    return {"overall_score": sum(row["overall_score"] for row in results) / len(results)}
'''

_DOCS = [
    {"prompt": "a red apple on a wooden table", "weight": 1},
    {"prompt": "two cats sleeping on a sofa", "weight": 1},  # the judge answers "N/A"
    {"prompt": "a blue car parked next to a tree", "weight": 1},
    {"prompt": "three yellow balloons in the sky"},  # no weight (null once loaded): the hook raises TypeError
]


def _write_benchmark(root: Path, extra_lines: tuple[str, ...] = ()) -> Path:
    benchmark = root / "fragile_bench"
    benchmark.mkdir(parents=True)
    (benchmark / "benchmark.yaml").write_text(
        "\n".join(
            [
                "benchmark: fragile_bench",
                "task_type: t2i",
                "dataset:",
                "  path: json",
                "  split: train",
                "  kwargs:",
                "    data_files: data.jsonl",
                "doc_to_generation_plan: !function utils.doc_to_generation_plan",
                "process_request: !function utils.process_request",
                "process_results: !function utils.process_results",
                "aggregate_results: !function utils.aggregate_results",
                *extra_lines,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (benchmark / "utils.py").write_text(_UTILS, encoding="utf-8")
    (benchmark / "data.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in _DOCS), encoding="utf-8")
    return benchmark


@contextmanager
def _judge(
    tmp_path: Path,
    always_na: bool = False,
    cats_na_times: int | None = None,
    fail_after: int | None = None,
    **settings: Any,
) -> Iterator[tuple[Path, ChatServer]]:
    """A judge that answers "4". With ``always_na`` it answers "N/A"; "two cats" gets "N/A" ``cats_na_times`` times
    (None: every time); after ``fail_after`` requests the server is gone and every request fails. ``settings`` go
    into the judge config."""
    cats_na_left = cats_na_times

    def reply(body: dict[str, Any]) -> str | int:
        nonlocal cats_na_left
        cats_na = "two cats" in json.dumps(body["messages"]) and (cats_na_left is None or cats_na_left > 0)
        if cats_na and cats_na_left is not None:
            cats_na_left -= 1
        if fail_after is not None and len(judge.requests) > fail_after:
            return 500
        return "N/A" if always_na or cats_na else "4"

    with chat_server(reply) as judge:
        yield judge.write_judge_config(tmp_path / "judge.yaml", **settings), judge


def _run(
    tmp_path: Path, judge_config: Path, expect_success: bool = True, benchmark_lines: tuple[str, ...] = ()
) -> subprocess.CompletedProcess[str]:
    benchmarks = tmp_path / "benchmarks"
    _write_benchmark(benchmarks, benchmark_lines)
    launch = write_launch(
        tmp_path,
        ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
        benchmarks="fragile_bench",
        images_per_prompt=1,
    )
    return run_cli(
        launch,
        {"IMG_EVAL_BENCHMARK_PATHS": os.pathsep.join([str(benchmarks), str(GOLDEN_DIR / "benchmarks")])},
        expect_success=expect_success,
    )


def test_docs_whose_process_results_raise_are_left_out(tmp_path: Path) -> None:
    with _judge(tmp_path) as (judge_config, _):
        proc = _run(tmp_path, judge_config)

    eval_dir = tmp_path / "out" / "runs" / "dummy" / "none" / "fragile_bench" / "eval"
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall_score"] == 4.0
    assert summary["num_evaluated"] == 2
    assert summary["num_process_results_failed"] == 2
    rows = [json.loads(line) for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    errors = {row["doc_id"]: row.get("process_results_error") for row in rows}
    assert errors[1] == "ValueError: could not convert string to float: 'N/A'"
    assert errors[3] == "TypeError: unsupported operand type(s) for *: 'float' and 'NoneType'"
    assert rows[1]["evaluation"] == ["N/A"]
    assert "process_results failed for 2/4 docs" in proc.stderr
    # The OpenAI SDK's HTTP client (httpx; httpx2 from openai 3) logs one INFO line per request: a full GEdit run
    # would bury the progress lines and grow run.log by tens of thousands of them.
    run_log = (eval_dir.parent / "run.log").read_text(encoding="utf-8")
    assert "HTTP Request:" not in run_log and "HTTP Request:" not in proc.stderr


def test_benchmark_fails_when_process_results_raises_on_every_doc(tmp_path: Path) -> None:
    with _judge(tmp_path, always_na=True) as (judge_config, _):
        proc = _run(tmp_path, judge_config, expect_success=False)

    assert proc.returncode == 1
    assert "Benchmark hook failed: process_results" in proc.stderr


def test_benchmark_asks_again_for_replies_it_could_not_use(tmp_path: Path) -> None:
    """Benchmarks configure judge_parse_retry_max_rounds to retry unparsable replies per official
    evaluation protocols."""
    with _judge(tmp_path, cats_na_times=1) as (judge_config, judge):
        proc = _run(tmp_path, judge_config, benchmark_lines=("judge_parse_retry_max_rounds: 2",))

    summary = json.loads(
        (tmp_path / "out" / "runs" / "dummy" / "none" / "fragile_bench" / "eval" / "summary.json").read_text()
    )
    assert summary["num_evaluated"] == 3  # "two cats" is scored from its second reply; the doc without weight never is
    assert summary["num_process_results_failed"] == 1
    assert "Parse-retry round 1/2: retrying 2/4 requests" in proc.stderr
    assert "Parse-retry round 2/2: retrying 1/4 requests" in proc.stderr
    assert len(judge.requests) == 4 + 2 + 1


def test_judge_profile_parse_retry_max_rounds_overrides_the_benchmark(tmp_path: Path) -> None:
    with _judge(tmp_path, cats_na_times=1, parse_retry_max_rounds=0) as (judge_config, judge):
        proc = _run(tmp_path, judge_config, benchmark_lines=("judge_parse_retry_max_rounds: 2",))

    summary = json.loads(
        (tmp_path / "out" / "runs" / "dummy" / "none" / "fragile_bench" / "eval" / "summary.json").read_text()
    )
    assert summary["num_evaluated"] == 2
    assert "Parse-retry" not in proc.stderr
    assert len(judge.requests) == 4


_THREE_QUESTIONS_UTILS = """
from __future__ import annotations


def doc_to_generation_plan(doc):
    return [{"prompt": doc["prompt"]}]


def process_request(doc, image_paths):
    return [
        {"messages": [{"role": "user", "content": [
            {"type": "image_path", "image_path": image_paths[0]},
            {"type": "text", "text": f"Question {k}, rate 1-5: {doc['prompt']}"},
        ]}]}
        for k in range(3)
    ]


def process_results(doc, results):
    scores, unusable = [], []
    for position, reply in enumerate(results):
        try:
            scores.append(float(str(reply).split()[-1]))
        except ValueError:
            unusable.append(position)
    return {
        "overall_score": sum(scores) / len(scores) if scores else None,
        "num_parse_failed": len(unusable),
        "retry_request_indices": unusable,
        "evaluation": results,
    }


def aggregate_results(results):
    scored = [row["overall_score"] for row in results if row["overall_score"] is not None]
    return {"overall_score": sum(scored) / len(scored), "num_evaluated": len(results)}
"""


def test_only_the_replies_a_benchmark_could_not_use_are_asked_again(tmp_path: Path) -> None:
    """Only unparsable judge replies are resent on parse retries, preserving valid replies already collected."""
    benchmarks = tmp_path / "benchmarks"
    benchmark = benchmarks / "three_questions"
    benchmark.mkdir(parents=True)
    (benchmark / "benchmark.yaml").write_text(
        "\n".join(
            [
                "benchmark: three_questions",
                "dataset:",
                "  path: json",
                "  split: train",
                "  kwargs:",
                "    data_files: data.jsonl",
                "judge_parse_retry_max_rounds: 2",
                "doc_to_generation_plan: !function utils.doc_to_generation_plan",
                "process_request: !function utils.process_request",
                "process_results: !function utils.process_results",
                "aggregate_results: !function utils.aggregate_results",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (benchmark / "utils.py").write_text(_THREE_QUESTIONS_UTILS, encoding="utf-8")
    prompts = ["a red apple on a wooden table", "two cats sleeping on a sofa", "a blue car parked next to a tree"]
    (benchmark / "data.jsonl").write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts), encoding="utf-8")

    with _judge(tmp_path, cats_na_times=1) as (judge_config, judge):  # one "two cats" reply is "N/A", once
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks="three_questions",
            images_per_prompt=1,
        )
        proc = run_cli(
            launch, {"IMG_EVAL_BENCHMARK_PATHS": os.pathsep.join([str(benchmarks), str(GOLDEN_DIR / "benchmarks")])}
        )

    eval_dir = tmp_path / "out" / "runs" / "dummy" / "none" / "three_questions" / "eval"
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall_score"] == 4.0 and summary["num_evaluated"] == 3
    assert "Parse-retry round 1/2: retrying 1/9 requests" in proc.stderr
    assert len(judge.requests) == 9 + 1
    rows = [json.loads(line) for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["evaluation"] for row in rows] == [["4", "4", "4"]] * 3


def test_benchmark_fails_when_every_judge_request_fails(tmp_path: Path) -> None:
    """A benchmark fails if every judge request fails, preventing silent completion when endpoints are unreachable."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    judge_config = tmp_path / "judge.yaml"
    judge_config.write_text(
        "backend: remote\napi_pool:\n"
        f"  - model: fake-judge\n    base_url: http://127.0.0.1:{port}/v1\n"
        "    api_key: EMPTY\n    batch_size: 4\n    max_retries: 1\n    request_timeout: 30\n",
        encoding="utf-8",
    )
    launch = write_launch(
        tmp_path,
        ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
        benchmarks="golden_t2i",
        images_per_prompt=1,
    )
    proc = run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(GOLDEN_DIR / "benchmarks")}, expect_success=False)

    assert proc.returncode == 1
    assert re.search(r"All \d+ judge requests failed; first error: MLLM judge request failed", proc.stderr)
    assert "Connection error" in proc.stderr
    assert "Pipeline completed" not in proc.stderr


def test_benchmark_fails_when_the_judge_fails_every_re_ask(tmp_path: Path) -> None:
    """A benchmark fails when all initial judge requests and all subsequent parse retries fail."""
    with _judge(tmp_path, always_na=True, fail_after=4) as (judge_config, judge):
        proc = _run(
            tmp_path, judge_config, expect_success=False, benchmark_lines=("judge_parse_retry_max_rounds: 1",)
        )

    assert len(judge.requests) > 4  # includes retry requests
    assert proc.returncode == 1
    assert re.search(r"All 4 judge requests failed; first error: MLLM judge request failed", proc.stderr)
    assert "Pipeline completed" not in proc.stderr


def test_check_benchmark_fails_when_process_results_raises_on_any_doc(tmp_path: Path) -> None:
    benchmark = _write_benchmark(tmp_path / "benchmarks")
    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_")}
    env.update({"CUDA_VISIBLE_DEVICES": "", "HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"})
    command = [sys.executable, "-m", "img_eval.cli", "check-benchmark", str(benchmark), "--reply", "4"]
    proc = subprocess.run(
        [*command, "--dataset-dir", str(tmp_path / "ds")],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert proc.returncode == 1
    assert "check-benchmark fragile_bench: FAILED: process_results raised on 1 docs" in proc.stdout
    assert "TypeError: unsupported operand type(s) for *: 'float' and 'NoneType'" in proc.stderr


_COUNTED_UTILS = """
def doc_to_generation_plan(doc):
    return [{"prompt": doc["prompt"]}]


def process_request(doc, image_paths, benchmark_args=None):
    return {"messages": [{"role": "user", "content": [
        {"type": "image_path", "image_path": image_paths[0]},
        {"type": "text", "text": f"Rate 1-5: {doc['prompt']}"},
    ]}], "max_tokens": benchmark_args["max_tokens"]}


def process_results(doc, results):
    try:
        score, failed = float(str(results[0]).split()[-1]), 0
    except ValueError:
        score, failed = 0.0, 1  # an official rule: a reply without a score counts as wrong
    return {"overall_score": score, "num_requests": 1, "num_parse_failed": failed}


def aggregate_results(results):
    return {
        "overall_score": sum(r["overall_score"] for r in results) / len(results),
        "num_evaluated": len(results),
        "num_judge_requests": sum(r["num_requests"] for r in results),
        "FAILED_KEY": sum(r["num_parse_failed"] for r in results),
    }
"""


@pytest.mark.parametrize("failed_key", ["num_judge_parse_failed", "num_judge_requests_failed"])
def test_a_benchmark_that_could_not_use_most_replies_says_so_in_the_log(tmp_path: Path, failed_key: str) -> None:
    """When most judge replies cannot be used or parsed, the pipeline warns explicitly in the log."""
    benchmarks = tmp_path / "benchmarks"
    bench = benchmarks / "counted_bench"
    bench.mkdir(parents=True)
    (bench / "benchmark.yaml").write_text(
        "benchmark: counted_bench\ndataset:\n  path: json\n  split: train\n  kwargs:\n    data_files: data.jsonl\n"
        "benchmark_args:\n  max_tokens: 16\n"
        + "".join(f"{hook}: !function utils.{hook}\n" for hook in (
            "doc_to_generation_plan", "process_request", "process_results", "aggregate_results")),
        encoding="utf-8",
    )
    (bench / "utils.py").write_text(_COUNTED_UTILS.replace("FAILED_KEY", failed_key), encoding="utf-8")
    (bench / "data.jsonl").write_text("".join(json.dumps({"prompt": p}) + "\n" for p in ("a cat", "a dog")))
    with _judge(tmp_path, always_na=True) as (judge_config, _server):
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks="counted_bench",
            images_per_prompt=1,
        )
        proc = run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(benchmarks)})
    assert f"counted_bench: 2 of 2 judge replies could not be used (summary: {failed_key})" in proc.stderr
    assert "(16 here)" in proc.stderr
