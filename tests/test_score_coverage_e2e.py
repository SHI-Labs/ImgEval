"""``summary.json`` says what a score rests on: ``coverage`` is the share of the documents that were to be scored
that got a score.

A document is left out of the scores when one of its images is missing (a refused request, for example), when its
``process_results`` raised, or when the benchmark gave it no score: it lowers the coverage. A document the benchmark
generates but, by design, does not have judged (its ``doc_is_judged`` hook) was never to be scored: it is counted in
``num_not_judged`` and is in neither side of the ratio, so a complete run reports 100%. The line that ends the
evaluation in the log states the coverage whenever it is below 100%.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from img_eval.benchmarks.base import coverage_note
from tests.golden_support import fake_judge_server, run_cli, write_launch

# A dummy model whose "provider" refuses the documents named in REFUSE_DOCS.
_REFUSING_MODEL = '''
import os

from img_eval.inference.base import Refusal
from img_eval.models.dummy import DummyModel


class RefusingModel(DummyModel):
    def generate(self, requests):
        outputs = super().generate(requests)
        refused = {int(token) for token in os.environ.get("REFUSE_DOCS", "").split(",") if token}
        for position, request in enumerate(requests):
            if request.metadata["doc_index"] in refused:
                outputs[position] = Refusal("content_policy_violation")
        return outputs
'''

# A judged benchmark that leaves a document without a usable reply out of the scores, as most built-in ones do, and
# that only generates its "sketch" documents: they are not judged, as ImgEdit's multi-turn documents are not.
_UTILS = '''
def doc_to_generation_plan(doc):
    return [{"prompt": doc["prompt"]}]


def doc_is_judged(doc):
    return "sketch" not in doc["prompt"]


def process_request(doc, image_paths):
    return {"messages": [{"role": "user", "content": [
        {"type": "image_path", "image_path": image_paths[0]},
        {"type": "text", "text": f"Rate 1-5: {doc['prompt']}"},
    ]}], "temperature": 0.0, "max_tokens": 8}


def process_results(doc, results):
    if not doc_is_judged(doc):
        assert results == [], "a document that is not judged gets no request, so no reply"
        return {"overall_score": None, "num_requests": 0, "num_parse_failed": 0}
    unusable = "cats" in doc["prompt"]
    score = None if unusable else float(str(results[0]).split()[-1])
    return {"overall_score": score, "num_requests": 1, "num_parse_failed": int(unusable)}


def aggregate_results(results):
    scores = [r["overall_score"] for r in results if r["overall_score"] is not None]
    return {"overall_score": sum(scores) / len(scores) if scores else None, "num_evaluated": len(results),
            "num_judge_requests": sum(r["num_requests"] for r in results),
            "num_judge_parse_failed": sum(r["num_parse_failed"] for r in results)}
'''


def _reward_run(tmp_path: Path, refuse: str, dataset_limit: int = -1):
    (tmp_path / "refusing_model.py").write_text(_REFUSING_MODEL, encoding="utf-8")
    profiles = tmp_path / "reward.yaml"
    profiles.write_text("dummy:\n  inference_backend: accelerate\n", encoding="utf-8")
    launch = write_launch(
        tmp_path, ["    reward_model_config:", "      backend: dummy", f"      config_path: {profiles}"],
        benchmarks="golden_t2i", images_per_prompt=1, dataset_limit=dataset_limit,
    )
    text = launch.read_text(encoding="utf-8")
    text = text.replace("  model_name: dummy\n", "  model_name: refusing\n  adapter: refusing_model:RefusingModel\n")
    launch.write_text(text, encoding="utf-8")
    proc = run_cli(launch, {"PYTHONPATH": str(tmp_path), "REFUSE_DOCS": refuse})
    eval_dir = tmp_path / "out" / "runs" / "refusing" / "none" / "golden_t2i" / "eval_dummy"
    return json.loads((eval_dir / "summary.json").read_text(encoding="utf-8")), " ".join(proc.stderr.split())


def test_a_complete_run_has_coverage_one_and_the_log_does_not_mention_it(tmp_path: Path) -> None:
    summary, log = _reward_run(tmp_path, refuse="")

    assert summary["coverage"] == 1.0
    assert (summary["num_expected_samples"], summary["num_evaluated"], summary["num_missing_images"]) == (4, 4, 0)
    assert "[EVALUATION] DONE evaluated=4" in log and "coverage=" not in log


def test_a_refused_document_lowers_the_coverage_and_the_log_says_so(tmp_path: Path) -> None:
    summary, log = _reward_run(tmp_path, refuse="1")

    assert summary["coverage"] == 0.75
    assert (summary["num_expected_samples"], summary["num_evaluated"], summary["num_missing_images"]) == (4, 3, 1)
    assert "[EVALUATION] DONE evaluated=3 coverage=75.0% (3 of 4 documents scored)" in log


def test_coverage_is_relative_to_the_documents_of_the_run(tmp_path: Path) -> None:
    """``dataset_limit`` sets how many documents the run has; scoring all of them is full coverage."""
    summary, log = _reward_run(tmp_path, refuse="", dataset_limit=2)

    assert (summary["coverage"], summary["num_expected_samples"]) == (1.0, 2)
    assert "coverage=" not in log


def _judged_run(tmp_path: Path, prompts: list[str], refuse: str = "", reward: bool = False):
    """Run the benchmark above over ``prompts`` with the fake judge (or the dummy reward model); the model's
    "provider" refuses the documents named in ``refuse``."""
    bench = tmp_path / "benchmarks" / "sketch_bench"
    bench.mkdir(parents=True)
    hooks = ("doc_to_generation_plan", "doc_is_judged", "process_request", "process_results", "aggregate_results")
    (bench / "benchmark.yaml").write_text(
        "benchmark: sketch_bench\ndataset:\n  path: data.jsonl\n"
        + "".join(f"{hook}: !function utils.{hook}\n" for hook in hooks),
        encoding="utf-8",
    )
    (bench / "utils.py").write_text(_UTILS, encoding="utf-8")
    (bench / "data.jsonl").write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts), encoding="utf-8")
    (tmp_path / "refusing_model.py").write_text(_REFUSING_MODEL, encoding="utf-8")
    env = {"IMG_EVAL_BENCHMARK_PATHS": str(tmp_path / "benchmarks"), "PYTHONPATH": str(tmp_path),
           "REFUSE_DOCS": refuse}

    def run(evaluator_lines: list[str]):
        launch = write_launch(tmp_path, evaluator_lines, benchmarks="sketch_bench", images_per_prompt=1)
        text = launch.read_text(encoding="utf-8")
        launch.write_text(
            text.replace("  model_name: dummy\n", "  model_name: refusing\n  adapter: refusing_model:RefusingModel\n"),
            encoding="utf-8",
        )
        return run_cli(launch, env)

    if reward:
        profiles = tmp_path / "reward.yaml"
        profiles.write_text("dummy:\n  inference_backend: accelerate\n", encoding="utf-8")
        proc = run(["    reward_model_config:", "      backend: dummy", f"      config_path: {profiles}"])
        asked = 0
    else:
        with fake_judge_server() as judge:
            config = judge.write_config(tmp_path / "judge.yaml")
            proc = run(["    mllm_as_judge_config:", f"      config_path: {config}"])
            asked = len(judge.bodies)
    eval_dir = tmp_path / "out" / "runs" / "refusing" / "none" / "sketch_bench" / ("eval_dummy" if reward else "eval")
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    return summary, " ".join(proc.stderr.split()), asked


_PROMPTS = ["a red apple", "a blue car", "a sketch of a kite", "three balloons", "a sketch of a boat"]


def test_a_document_the_benchmark_gives_no_score_lowers_the_coverage(tmp_path: Path) -> None:
    """Its images exist and it reached the hooks (``num_evaluated``), but no score rests on it."""
    summary, log, _ = _judged_run(tmp_path, ["a red apple", "two cats sleeping", "a blue car", "three balloons"])

    assert summary["coverage"] == 0.75
    assert (summary["num_expected_samples"], summary["num_evaluated"], summary["num_missing_images"]) == (4, 4, 0)
    assert "num_not_judged" not in summary
    assert "[EVALUATION] DONE evaluated=4 coverage=75.0% (3 of 4 documents scored)" in log


def test_documents_that_are_not_judged_by_design_are_outside_the_coverage(tmp_path: Path) -> None:
    """Two of the five documents are only generated: the run is complete with the other three scored."""
    summary, log, asked = _judged_run(tmp_path, _PROMPTS)

    assert asked == 3  # no request for a document that is not judged
    assert (summary["coverage"], summary["num_not_judged"]) == (1.0, 2)
    assert (summary["num_expected_samples"], summary["num_evaluated"], summary["num_missing_images"]) == (5, 5, 0)
    assert "[EVALUATION] DONE evaluated=5" in log and "coverage=" not in log


def test_a_missing_image_counts_only_for_a_document_that_was_to_be_scored(tmp_path: Path) -> None:
    """A refused document that is not judged anyway leaves the coverage at 100%; a refused judged one lowers it,
    and the ratio is over the three documents that were to be scored."""
    summary, log, _ = _judged_run(tmp_path / "sketch_refused", _PROMPTS, refuse="2")
    assert (summary["coverage"], summary["num_not_judged"], summary["num_missing_images"]) == (1.0, 2, 1)
    assert "coverage=" not in log

    summary, log, _ = _judged_run(tmp_path / "judged_refused", _PROMPTS, refuse="1")
    assert summary["coverage"] == pytest.approx(2 / 3)
    assert (summary["num_not_judged"], summary["num_missing_images"]) == (2, 1)
    assert "[EVALUATION] DONE evaluated=4 coverage=66.6% (2 of 3 documents scored)" in log


def test_a_run_with_no_document_to_score_has_no_coverage(tmp_path: Path) -> None:
    """Every document is only generated: there is nothing to take a share of, so the coverage is null."""
    summary, log, asked = _judged_run(tmp_path, ["a sketch of a kite", "a sketch of a boat"])

    assert asked == 0
    assert (summary["coverage"], summary["num_not_judged"], summary["num_expected_samples"]) == (None, 2, 2)
    assert "[EVALUATION] DONE evaluated=2" in log and "coverage=" not in log


def test_a_reward_model_scores_the_documents_a_judge_leaves_out(tmp_path: Path) -> None:
    """``doc_is_judged`` is about the judge: a reward model scores every document's image."""
    summary, log, _ = _judged_run(tmp_path, _PROMPTS, reward=True)

    assert (summary["coverage"], summary["num_evaluated"]) == (1.0, 5)
    assert "num_not_judged" not in summary and "coverage=" not in log


@pytest.mark.parametrize(
    ("summary", "note"),
    [
        ({"coverage": 1.0, "num_expected_samples": 8}, ""),
        ({"coverage": 0.875, "num_expected_samples": 8}, " coverage=87.5% (7 of 8 documents scored)"),
        ({"coverage": 0.0, "num_expected_samples": 3}, " coverage=0.0% (0 of 3 documents scored)"),
        # Rounded down: 9,999 of 10,000 documents is not "100.0%".
        ({"coverage": 0.9999, "num_expected_samples": 10000}, " coverage=99.9% (9999 of 10000 documents scored)"),
        # The documents that are not judged by design are not among those to be scored.
        ({"coverage": 0.875, "num_expected_samples": 10, "num_not_judged": 2},
         " coverage=87.5% (7 of 8 documents scored)"),
        ({"coverage": None, "num_expected_samples": 2, "num_not_judged": 2}, ""),  # nothing was to be scored
        ({"num_expected_samples": 8}, ""),  # a benchmark class of its own that reports no coverage
        ({"coverage": None, "num_expected_samples": 0}, ""),
    ],
)
def test_the_note_for_the_log_line(summary: dict, note: str) -> None:
    assert coverage_note(summary) == note
