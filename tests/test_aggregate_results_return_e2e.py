"""What ``aggregate_results`` returns becomes the summary: a mapping, or a number taken as the overall score.

Anything else (a forgotten ``return``, a list) fails the benchmark with an error that names the hook; it is not
turned into a score.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.golden_support import fake_judge_server, run_cli, write_launch

_UTILS = '''
def doc_to_generation_plan(doc):
    return [{"prompt": doc["prompt"]}]


def process_request(doc, image_paths):
    return {"messages": [{"role": "user", "content": [
        {"type": "image_path", "image_path": image_paths[0]},
        {"type": "text", "text": f"Rate 1-5: {doc['prompt']}"},
    ]}], "temperature": 0.0, "max_tokens": 8}


def process_results(doc, results):
    return {"overall_score": float(str(results[0]).split()[-1]), "num_requests": 1, "num_parse_failed": 0}


def aggregate_results(results):
    scores = [r["overall_score"] for r in results]
    summary = {"overall_score": sum(scores) / len(scores), "num_evaluated": len(results)}
    RETURN
'''


def _run(tmp_path: Path, returns: str, expect_success: bool):
    bench = tmp_path / "benchmarks" / "summary_bench"
    bench.mkdir(parents=True)
    (bench / "benchmark.yaml").write_text(
        "benchmark: summary_bench\ndataset:\n  path: data.jsonl\n"
        + "".join(f"{hook}: !function utils.{hook}\n" for hook in (
            "doc_to_generation_plan", "process_request", "process_results", "aggregate_results")),
        encoding="utf-8",
    )
    (bench / "utils.py").write_text(_UTILS.replace("RETURN", returns), encoding="utf-8")
    prompts = ["a red apple", "a blue car", "three balloons"]
    (bench / "data.jsonl").write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts), encoding="utf-8")
    with fake_judge_server() as judge:
        config = judge.write_config(tmp_path / "judge.yaml")
        launch = write_launch(
            tmp_path, ["    mllm_as_judge_config:", f"      config_path: {config}"], benchmarks="summary_bench",
            images_per_prompt=1,
        )
        env = {"IMG_EVAL_BENCHMARK_PATHS": str(tmp_path / "benchmarks")}
        proc = run_cli(launch, env, expect_success=expect_success)
    return proc, tmp_path / "out" / "runs" / "dummy" / "none" / "summary_bench" / "eval"


@pytest.mark.parametrize(("returns", "returned"), [("pass", "NoneType"), ("return [summary]", "list")])
def test_a_hook_that_returns_no_summary_fails_the_benchmark_and_is_named(
    tmp_path: Path, returns: str, returned: str
) -> None:
    """A forgotten ``return`` (None) or a list is an error, not ``overall_score: 0.0`` with exit status 0, which
    would read like a model that scored nothing."""
    proc, eval_dir = _run(tmp_path, returns, expect_success=False)

    assert proc.returncode == 1
    hook = f"{tmp_path / 'benchmarks' / 'summary_bench' / 'utils.py'}:"
    assert f"aggregate_results ({hook}" in proc.stderr  # the hook's file and line
    assert f"Root cause: TypeError: aggregate_results returned {returned}; it must return the summary" in proc.stderr
    assert not (eval_dir / "summary.json").exists()
    failure = json.loads((eval_dir / "debug_failure.json").read_text(encoding="utf-8"))
    assert failure["hook_debug"]["hook"] == "aggregate_results"


def test_a_number_is_the_overall_score(tmp_path: Path) -> None:
    _, eval_dir = _run(tmp_path, 'return summary["overall_score"]', expect_success=True)

    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summary["overall_score"] == pytest.approx(sum(row["overall_score"] for row in rows) / 3)
    assert (summary["benchmark"], summary["num_evaluated"]) == ("summary_bench", 3)
