"""RISEBench scores like PhoenixZ810/RISEBench's RISEBench/gpt_eval.py (@ aac4c6f, with ce8cba3's completion rule):
eval_vanilla's questions, main()'s score extraction and positional reading, calculate_score, calculate_completion,
and the table's Accuracy as the headline. The judge, its decoding and image handling are img_eval's choice and are not
checked here.

The expected values were computed once with those official functions (gpt_eval.py main() on the same replies), except
where two of its tests are true for every pandas row: calculate_score weights only consistency-free items 0.2 / 0.8
here, and a logical item gets the dataset's reasoning prompt (prompt_logical_img_wo_q only with reasoning_wo_ins).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import chat_server, gradient_image, run_cli, write_launch


def _reply(score: int | str) -> str:
    return f"Step by step.\n\n**Final Score:** **{score}**"


def test_risebench_sends_the_dataset_prompts_with_their_images(tmp_path: Path) -> None:
    """Each judged dimension gets the dataset's prompt, then its reference or original image, then the output. A logical
    item with a reference image keeps its prompt with the problem: gpt_eval.py:196-203's `'reasoning_wo_ins' in item`
    is true for every pandas row, so the official script sent all of them prompt_logical_img_wo_q."""
    spec = get_benchmark_spec("risebench")
    assert spec.process_request is not None
    output = tmp_path / "logical_reasoning_1.png"
    gradient_image((64, 64)).save(output)
    doc = {
        "subset": "logical_reasoning",
        "consistency_prompt": "Is the grid kept?",
        "reasoning_prompt": "Problem: solve the maze. Is Image 2 the answer of Image 1?",
        "quality_prompt": "",
        "consistency_ref_key": "reference_image",
        "reasoning_ref_key": "reference_image",
        "source_image": gradient_image((64, 64)),
        "reference_image": gradient_image((48, 48)),
    }
    consistency, reasoning = spec.process_request(doc, [str(output)], dict(spec.benchmark_args))
    # gpt_eval.py:209-249: the prompt, then the reference image, then the output.
    reference = {"type": "image", "image": doc["reference_image"]}
    output_part = {"type": "image_path", "image_path": str(output)}
    question = {"type": "text", "text": "Is the grid kept?"}
    assert consistency["messages"][0]["content"] == [question, reference, output_part]
    assert reasoning["messages"][0]["content"] == [
        {"type": "text", "text": doc["reasoning_prompt"]}, reference, output_part
    ]

    # A logical item with a text answer keeps its prompt and gets the output image only.
    text_doc = doc | {"consistency_ref_key": "source_image", "reasoning_ref_key": "", "reference_image": None}
    _, reasoning = spec.process_request(text_doc, [str(output)], dict(spec.benchmark_args))
    assert reasoning["messages"][0]["content"] == [{"type": "text", "text": doc["reasoning_prompt"]}, output_part]


# (case, subset, (consistency, reasoning, quality) replies, None where the item has no such judge,
#  expected (ApprConsistency, Reasoning, VisualPlausibility, score, complete))
_SAMPLES = [
    ("all fives", "temporal_reasoning", (_reply(5), _reply(5), _reply(5)), (5, 5, 5, 5.0, 1)),
    # 0.3 * consistency + 0.5 * reasoning + 0.2 * plausibility. calculate_score's `'consistency_free' in row and
    # row['consistency_free']` is true for every row (NaN is truthy): the official code weights it 0.2 / 0.8, 3.4.
    ("weights", "spatial_reasoning", (_reply(4), _reply(3), _reply(5)), (4, 3, 5, 3.7, 0)),
    # A consistency-free item is complete with reasoning and plausibility at 5.
    ("consistency-free", "temporal_reasoning", (None, _reply(5), _reply(5)), (None, 5, 5, 5.0, 1)),
    ("reasoning 1 halves", "causal_reasoning", (_reply(5), _reply(1), _reply(5)), (5, 1, 5, 1.5, 0)),
    # One reply without a score leaves the sample unscored and incomplete.
    ("reasoning unscored", "temporal_reasoning", (_reply(5), "The edit looks plausible.", _reply(4)),
     (None, None, None, None, 0)),
    ("plausibility unscored", "spatial_reasoning", (_reply(5), _reply(5), "Looks fine."), (None, None, None, None, 0)),
    ("logical answers 1, 1", "logical_reasoning", (_reply(1), _reply(1), None), (5, 5, None, 5.0, 1)),
    ("logical answers 1, 0", "logical_reasoning", (_reply(1), _reply(0), None), (5, 1, None, 1.1, 0)),
    # main() joins the replies' numbers and reads them by position: three numbers are (consistency, reasoning,
    # plausibility) even for a logical item.
    ("numbers by position", "logical_reasoning", (_reply(1), "**Final Score**: 1, 0", None), (1, 1, 0, 1.0, 0)),
    ("Final Scores, lowercase", "causal_reasoning", ("**Final Score**: 3", "Final Scores: 4", "final score 5"),
     (3, 4, 5, 3.9, 0)),
    ("first match with a number", "spatial_reasoning",
     (_reply(5), "Final Score: N/A\n**Final Score:** **2**", _reply(4)), (5, 2, 4, 3.3, 0)),
]


def test_risebench_sample_scores() -> None:
    spec = get_benchmark_spec("risebench")
    assert spec.process_results is not None
    mismatches = []
    for case, subset, replies, official in _SAMPLES:
        doc = {
            "subset": subset,
            "consistency_prompt": "c" if replies[0] is not None else "",
            "reasoning_prompt": "r",
            "quality_prompt": "q" if replies[2] is not None else "",
            "consistency_weight": 0.3,
            "reasoning_weight": 0.5,
            "quality_weight": 0.2,
            "is_binary_score": subset == "logical_reasoning",
        }
        row = spec.process_results(doc, results=[reply for reply in replies if reply is not None])
        *dimensions, score, complete = official
        got = [row.get("appr_consistency"), row.get("reasoning"), row.get("visual_plausibility")]
        agrees = (
            got == dimensions
            and row.get("score") == (None if score is None else pytest.approx(score))
            and (row.get("complete"), row["overall_score"], row.get("scores_aligned")) == (complete, complete, True)
        )
        if not agrees:
            mismatches.append((case, got, row.get("score"), row.get("complete"), row["overall_score"]))
    assert mismatches == []


def test_risebench_keeps_a_sample_whose_numbers_do_not_line_up() -> None:
    """Four numbers: main() appends nothing for the sample and then fails on the column lengths. Kept here with each
    reply's first number and counted."""
    spec = get_benchmark_spec("risebench")
    assert spec.process_results is not None
    doc = {"subset": "temporal_reasoning", "consistency_prompt": "c", "reasoning_prompt": "r", "quality_prompt": "q"}
    row = spec.process_results(doc, results=["**Final Score**: 4, 5", _reply(5), _reply(5)])
    assert (row["appr_consistency"], row["reasoning"], row["visual_plausibility"], row["complete"]) == (4, 5, 5, 0)
    assert row["scores_aligned"] is False
    assert spec.aggregate_results is not None
    assert spec.aggregate_results([row])["num_unaligned_scores"] == 1


# The E2E fixture: (name, subset, subtask, consistency, reasoning, quality reply or None for no such judge,
# reference image)
_DOCS = [
    ("T1", "temporal_reasoning", "Life Progression", _reply(5), _reply(5), _reply(5), False),
    ("T2", "temporal_reasoning", "Life Progression", None, _reply(5), _reply(5), False),
    ("S1", "spatial_reasoning", "Viewpoint Generation", _reply(4), _reply(3), _reply(5), True),
    ("L1", "logical_reasoning", "Puzzle Solving", _reply(1), _reply(1), None, True),
    ("L2", "logical_reasoning", "Puzzle Solving", _reply(1), _reply(0), None, False),
    ("T3", "temporal_reasoning", "Material Progression", _reply(5), "The edit looks plausible.", _reply(4), False),
]


def _fixture_benchmark(tmp_path: Path) -> Path:
    """The built-in risebench hooks and benchmark.yaml over a local copy of _DOCS (Dataset.save_to_disk)."""
    import datasets

    builtin = get_benchmark_spec("risebench").yaml_path.parent
    bench = tmp_path / "benchmarks" / "risebench_fixture"
    bench.mkdir(parents=True)
    (bench / "utils.py").write_text((builtin / "utils.py").read_text(encoding="utf-8"), encoding="utf-8")
    yaml_text = (builtin / "benchmark.yaml").read_text(encoding="utf-8")
    assert yaml_text.startswith("benchmark: risebench\n") and "  path: shi-labs/RISEBench\n" in yaml_text
    yaml_text = yaml_text.replace("benchmark: risebench\n", "benchmark: risebench_fixture\n", 1)
    yaml_text = re.sub(r"  kwargs:\n    revision: \S+[^\n]*\n", "", yaml_text)  # the hub dataset's pinned revision
    (bench / "benchmark.yaml").write_text(yaml_text.replace("  path: shi-labs/RISEBench\n", "  path: data\n"), "utf-8")
    rows = []
    for i, (name, subset, subtask, consistency, _, quality, has_reference) in enumerate(_DOCS):
        consistency_ref_key = "reference_image" if name == "L1" else "source_image"
        rows.append(
            {
                "subset": subset,
                "prompt": f"{name}: edit the image",
                "source_image": gradient_image((40 + 8 * i, 32)),
                "reference_image": gradient_image((24, 24 + 8 * i)) if has_reference else None,
                "reference": "",
                "reference_txt": "a square" if name == "L2" else "",
                "consistency_prompt": f"{name} consistency" if consistency is not None else "",
                "reasoning_prompt": f"{name} reasoning",
                "quality_prompt": f"{name} quality" if quality is not None else "",
                "consistency_ref_key": "" if consistency is None else consistency_ref_key,
                "reasoning_ref_key": "reference_image" if has_reference else "",
                "eval_temperature": 0.0,
                "is_binary_score": subset == "logical_reasoning",
                "consistency_weight": 0.0 if consistency is None else 0.3,
                "reasoning_weight": 0.7 if subset == "logical_reasoning" else 0.5 if consistency is not None else 0.8,
                "quality_weight": 0.0 if quality is None else 0.2,
                "subtask": subtask,
            }
        )
    string, number = datasets.Value("string"), datasets.Value("float64")
    features = datasets.Features(
        {
            "subset": string,
            "prompt": string,
            "source_image": datasets.Image(),
            "reference_image": datasets.Image(),
            "reference": string,
            "reference_txt": string,
            "consistency_prompt": string,
            "reasoning_prompt": string,
            "quality_prompt": string,
            "consistency_ref_key": string,
            "reasoning_ref_key": string,
            "eval_temperature": number,
            "is_binary_score": datasets.Value("bool"),
            "consistency_weight": number,
            "reasoning_weight": number,
            "quality_weight": number,
            "subtask": string,
        }
    )
    datasets.DatasetDict({"test": datasets.Dataset.from_list(rows, features=features)}).save_to_disk(bench / "data")
    return bench


def test_risebench_reports_the_official_table_with_accuracy_as_overall(tmp_path: Path) -> None:
    bench = _fixture_benchmark(tmp_path)
    replies = {}
    for name, _, _, consistency, reasoning, quality, _ in _DOCS:
        replies.update({f"{name} consistency": consistency, f"{name} reasoning": reasoning, f"{name} quality": quality})

    def reply(body: dict[str, Any]) -> str:
        return replies[body["messages"][0]["content"][0]["text"]]

    with chat_server(reply) as judge:
        judge_config = judge.write_judge_config(tmp_path / "judge.yaml")
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks="risebench_fixture",
            images_per_prompt=1,
        )
        run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(bench.parent)})

    summary = json.loads((tmp_path / "out/runs/dummy/none/risebench_fixture/eval/summary.json").read_text())
    # gpt_eval.py:484-528's Overall row: Accuracy 3 / 6 (T1, T2, L1), Score-Origin 3.96, Score-Percentage 74.0 (S1
    # weighted 0.3 / 0.5 / 0.2: 3.7; the official code's NaN-truthy test weighs it 0.2 / 0.8).
    assert summary["overall_score"] == pytest.approx(0.5)
    assert summary["score_origin"] == pytest.approx(3.96)
    assert summary["score_percentage"] == pytest.approx(74.0)
    expected_categories = {
        "temporal_reasoning": (2 / 3, 5.0, 100.0, 3, 2),
        "spatial_reasoning": (0.0, 3.7, 67.5, 1, 1),
        "logical_reasoning": (0.5, 3.05, 51.25, 2, 2),
    }
    assert list(summary["category_scores"]) == list(expected_categories)
    for category, (accuracy, origin, percentage, evaluated, scored) in expected_categories.items():
        scores = summary["category_scores"][category]
        assert (scores["accuracy"], scores["score_origin"]) == (pytest.approx(accuracy), pytest.approx(origin))
        assert scores["score_percentage"] == pytest.approx(percentage)
        assert (scores["num_evaluated"], scores["num_scored"]) == (evaluated, scored)
    # gpt_eval.py:504-517: the same per subtask.
    subtasks = {name: (row["accuracy"], row["score_origin"]) for name, row in summary["subtask_scores"].items()}
    assert subtasks == {
        "Life Progression": (1.0, 5.0),
        "Material Progression": (0.0, None),
        "Puzzle Solving": (0.5, pytest.approx(3.05)),
        "Viewpoint Generation": (0.0, pytest.approx(3.7)),
    }
    # Overall_Reasoning 3.80, Overall_ApprConsistency 4.75, Overall_VisualPlausibility_total 5.00; per category.
    expected_dimensions = {
        "overall": {"Reasoning": 3.8, "ApprConsistency": 4.75, "VisualPlausibility": 5.0},
        "temporal_reasoning": {"Reasoning": 5.0, "ApprConsistency": 5.0, "VisualPlausibility": 5.0},
        "spatial_reasoning": {"Reasoning": 3.0, "ApprConsistency": 4.0, "VisualPlausibility": 5.0},
        "logical_reasoning": {"Reasoning": 3.0, "ApprConsistency": 5.0},
    }
    dimensions = {
        group: {name: scores["score_origin"] for name, scores in values.items()}
        for group, values in summary["dimension_scores"].items()
    }
    assert dimensions == {group: pytest.approx(values) for group, values in expected_dimensions.items()}
    assert summary["dimension_scores"]["overall"]["Reasoning"]["score_percentage"] == pytest.approx(70.0)
    assert (summary["num_scored"], summary["num_unscored"], summary["num_judge_parse_failed"]) == (5, 1, 1)

    # On the wire: one request per judge (T2 has no consistency judge, logical items no plausibility one), not asked
    # again, the prompt first, then the images.
    assert len(judge.bodies) == 15 == summary["num_judge_requests"]
    for body in judge.bodies:
        text, *images = body["messages"][0]["content"]
        assert text["type"] == "text" and 1 <= len(images) <= 2
        assert all(image["type"] == "image_url" for image in images)
    texts = [body["messages"][0]["content"][0]["text"] for body in judge.bodies]
    assert "L1 reasoning" in texts and "T2 consistency" not in texts
