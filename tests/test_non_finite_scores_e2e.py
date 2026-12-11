"""NaN and infinite scores are treated as failures rather than numeric scores.

Strict JSON parsers reject unquoted NaN values, and non-finite numbers corrupt downstream averages. Documents or
reward evaluations returning NaN or Inf are excluded from aggregate metrics, and summaries containing them fail.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from tests.golden_support import GOLDEN_DIR, REPO_ROOT, fake_judge_server, run_cli, write_launch

_UTILS = '''
import math


def doc_to_generation_plan(doc):
    return [{"prompt": doc["prompt"]}]


def process_request(doc, image_paths):
    return {"messages": [{"role": "user", "content": [
        {"type": "image_path", "image_path": image_paths[0]},
        {"type": "text", "text": f"Rate 1-5: {doc['prompt']}"},
    ]}], "temperature": 0.0, "max_tokens": 8}


def process_results(doc, results):
    score = float(str(results[0]).split()[-1])
    # e.g. a ratio over an empty set, computed with NumPy
    return {"overall_score": math.nan if "cats" in doc["prompt"] else score}


def aggregate_results(results):
    scores = [r["overall_score"] for r in results]
    return {"overall_score": sum(scores) / len(scores), "category_scores": {"count": CATEGORY}}
'''


def _strict_json(text: str) -> Any:
    def reject(constant: str) -> Any:
        raise ValueError(f"not JSON: {constant}")

    return json.loads(text, parse_constant=reject)


def _judged_run(tmp_path: Path, category: str, expect_success: bool) -> tuple[Any, Path]:
    bench = tmp_path / "benchmarks" / "nan_bench"
    bench.mkdir(parents=True)
    (bench / "benchmark.yaml").write_text(
        "benchmark: nan_bench\ndataset:\n  path: data.jsonl\n"
        + "".join(f"{hook}: !function utils.{hook}\n" for hook in (
            "doc_to_generation_plan", "process_request", "process_results", "aggregate_results")),
        encoding="utf-8",
    )
    (bench / "utils.py").write_text(_UTILS.replace("CATEGORY", category), encoding="utf-8")
    prompts = ["a red apple", "two cats sleeping", "a blue car", "three balloons"]
    (bench / "data.jsonl").write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts), encoding="utf-8")
    with fake_judge_server() as judge:
        config = judge.write_config(tmp_path / "judge.yaml")
        launch = write_launch(
            tmp_path, ["    mllm_as_judge_config:", f"      config_path: {config}"], benchmarks="nan_bench",
            images_per_prompt=1,
        )
        env = {"IMG_EVAL_BENCHMARK_PATHS": str(tmp_path / "benchmarks")}
        proc = run_cli(launch, env, expect_success=expect_success)
    return proc, tmp_path / "out" / "runs" / "dummy" / "none" / "nan_bench" / "eval"


def test_a_doc_whose_result_is_nan_is_left_out(tmp_path: Path) -> None:
    proc, eval_dir = _judged_run(tmp_path, category="1.0", expect_success=True)

    summary = _strict_json((eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["num_evaluated"] == 3 and summary["num_process_results_failed"] == 1
    assert math.isfinite(summary["overall_score"])
    rows = [_strict_json(line) for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[1]["process_results_error"].startswith("ValueError: overall_score is nan; scores must be finite")
    assert "process_results failed for 1/4 docs" in proc.stderr


def test_a_summary_that_holds_nan_fails_and_says_where(tmp_path: Path) -> None:
    proc, eval_dir = _judged_run(tmp_path, category="float('nan')", expect_success=False)

    assert proc.returncode == 1
    assert "summary.json: category_scores.count is nan, not a finite number" in proc.stderr
    assert not (eval_dir / "summary.json").exists()
    assert len((eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    _strict_json((eval_dir / "debug_failure.json").read_text(encoding="utf-8"))


_NAN_REWARD_RUN = """
import math
import sys

from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model


@register_reward_model("nan_for_cats", supported_inference_backends=("accelerate",))
class NaNForCats(BaseRewardModel):
    # Computes NaN for one prompt's image (fp16 overflow, a black image, ...).

    @classmethod
    def from_config(cls, cfg, backend):
        return cls()

    def score(self, prompts, images):
        return [math.nan if "cats" in prompt else 0.5 for prompt in prompts]


from img_eval.cli import main

main([sys.argv[1]])
"""


def test_a_reward_model_s_nan_score_is_a_failed_sample(tmp_path: Path) -> None:
    script = tmp_path / "run_with_nan_reward.py"
    script.write_text(_NAN_REWARD_RUN, encoding="utf-8")
    profiles = tmp_path / "reward.yaml"
    profiles.write_text("nan_for_cats:\n  inference_backend: accelerate\n", encoding="utf-8")
    launch = write_launch(
        tmp_path, ["    reward_model_config:", "      backend: nan_for_cats", f"      config_path: {profiles}"],
        benchmarks="golden_t2i", images_per_prompt=1,
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_INTERNAL_")}
    env.update({"IMG_EVAL_BENCHMARK_PATHS": str(GOLDEN_DIR / "benchmarks"), "CUDA_VISIBLE_DEVICES": "",
                "HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"})
    proc = subprocess.run([sys.executable, str(script), str(launch)], cwd=REPO_ROOT, env=env, capture_output=True,
                          text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]

    eval_dir = tmp_path / "out" / "runs" / "dummy" / "none" / "golden_t2i" / "eval_nan_for_cats"
    summary = _strict_json((eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["num_samples_failed"] == 1 and summary["overall_score"] == 0.5
    rows = [_strict_json(line) for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["overall_score"] for row in rows] == [0.5, None, 0.5, 0.5]
    assert "the reward model returned nan, not a finite score" in proc.stderr
