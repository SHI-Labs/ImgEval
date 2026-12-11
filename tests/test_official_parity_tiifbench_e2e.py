"""TIIF-Bench scores like the official v1 evaluation (github.com/A113N-W3I/TIIF-Bench @ cca586f: eval/eval_with_vlm.py,
eval/summary_results.py, eval/summary_dimension_results.py), the judge model and its decoding aside: same requests,
same yes/no parsing, asking again for replies that do not parse, and the official rounding of every reported number.

The expected values were computed once with the official code (format_questions_prompt and extract_yes_no, and the two
summary scripts run on the equivalent eval_results directory).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import chat_server, run_cli, write_launch

_QUESTIONS = [
    "Is there a cat in the image?  ",
    "Is there a microwave in the image?  ",
    "Is the cat on the bottom of the microwave?",
]
# format_questions_prompt(raw_prompt, _QUESTIONS) with each of the three official templates: SHA-256 and length.
_OFFICIAL_USER_TEXTS = {
    "e80c0aa3a262eef881d8cd37eac0ee54464d7c47c7ef466882a4535c7920bcb9": 710,
    "f68bca1a543d56d92331b28589dbbcddb01f940bef431f69171b8b8599556c63": 732,
    "459c80aa6387b1d5bd0ce4dc8ec56d7a6660c499d20b8e1aa91cce37ebe4acfc": 606,
}
_ROW_A = {  # data/test_prompts/2d_spatial_relation_prompts.jsonl line 0: in testmini
    "dimension": "2d_spatial_relation",
    "level": "basic",
    "category": "Relation",
    "short_description": "A cat is situated beneath a microwave.",
    "long_description": "Nestled in the comforting shadows and silence of the kitchen, the sleek and graceful form of "
    "a cat is quietly positioned beneath the looming and functional structure of the microwave, its presence both "
    "enigmatic and serene.",
    "yn_question_list": [
        "Is there a cat in the image?",
        "Is there a microwave in the image?",
        "Is the cat on the bottom of the microwave?",
    ],
    "yn_answer_list": ["yes", "yes", "yes"],
    "testmini": True,
}
_ROW_B = {  # line 8 of the same file: not in testmini
    "dimension": "2d_spatial_relation",
    "level": "basic",
    "category": "Relation",
    "short_description": "A frog is positioned on the left side of the table.",
    "long_description": "In a moment of serene stillness, a lone frog, embodying nature's subtle elegance, is perched "
    "gracefully on the farthest edge to the left side of the table, its presence silently conveying a tale of "
    "tranquility amidst an otherwise mundane setting.",
    "yn_question_list": [
        "Is there a frog in the image?",
        "Is there a table in the image?",
        "Is the frog on the left of the table?",
    ],
    "yn_answer_list": ["yes", "yes", "yes"],
    "testmini": False,
}
_ROW_C = {  # data/test_prompts/negation_prompts.jsonl line 0: in testmini
    "dimension": "negation",
    "level": "basic",
    "category": "Reasoning",
    "short_description": "The fork is not piercing the steak, remaining above it without breaking through the surface.",
    "long_description": "The polished, silver fork hovers with poised elegance above the thick, succulent steak, its "
    "glinting tines suspended in a moment of hesitation, refraining from the act of piercing through the tender "
    "surface, as if respecting the tacit boundary that separates the unmarred from the touched, maintaining its "
    "pristine stance while the tangible anticipation lingers above, waiting to complete its intended mission.",
    "yn_question_list": [
        "Is there a fork in the image?",
        "Is there a steak in the image?",
        "Does the fork pierce the steak?",
    ],
    "yn_answer_list": ["yes", "yes", "no"],
    "testmini": True,
}


def test_tiif_requests_ask_what_eval_with_vlm_asks() -> None:
    spec = get_benchmark_spec("tiifbench")
    assert spec.process_request is not None
    doc = {**_ROW_A, "yn_question_list": _QUESTIONS}
    requests = spec.process_request(doc, ["/gen/short.png", "/gen/long.png"], benchmark_args=dict(spec.benchmark_args))

    for request, image in zip(requests, ["/gen/short.png", "/gen/long.png"]):
        system, user = request["messages"]
        assert system == {"role": "system", "content": "You are a professional image critic."}
        text, image_part = user["content"]
        assert image_part == {"type": "image_path", "image_path": image}  # after the text
        # Matches the official template format, preserving leading newline.
        assert _OFFICIAL_USER_TEXTS.get(hashlib.sha256(text["text"].encode("utf-8")).hexdigest()) == len(text["text"])
    # The decoding is img_eval's; benchmark_args set the official run's (eval_with_vlm.py:98, temperature 1.0).
    assert spec.process_request(doc, ["/gen/short.png"], benchmark_args={"temperature": 1.0})["temperature"] == 1.0


# (reply, the preds of the official extract_yes_no or None where it raises OutputFormatError)
_OFFICIAL_PARSES = [
    ("yes, a cat.\nYes, a microwave.\nno, it is beside it.", ["yes", "yes", "no"]),
    ("Yes the cat is there\n\nNO.\nyes", ["yes", "no", "yes"]),
    ("  yes: cat  \n yesterday is not an answer\nno\nno", ["yes", "no", "no"]),
    ("1. yes, a cat\n2. yes\n3. no", None),
    ("yes\nno", None),
    ("yes, a cat\nyes\nno\nyes, extra line", None),
]


@pytest.mark.parametrize(("reply", "official_preds"), _OFFICIAL_PARSES)
def test_tiif_reply_parsing_is_the_official_extract_yes_no(reply: str, official_preds: list[str] | None) -> None:
    """Evaluates long prompts when prompt_variant is set to long, matching official extract_yes_no parsing."""
    spec = get_benchmark_spec("tiifbench")
    assert spec.process_results is not None
    doc = {**_ROW_A, "yn_answer_list": ["yes", "yes", "no"]}
    row = spec.process_results(doc, results=[reply], benchmark_args={"prompt_variant": "long"})
    (detail,) = row["variant_details"]
    assert detail["variant"] == "long"
    if official_preds is None:
        assert (detail["parse_failed"], row["num_parse_failed"]) == (True, 1)
        return
    expected = sum(p == g for p, g in zip(official_preds, ["yes", "yes", "no"]))
    assert (detail["parse_failed"], detail["num_correct"], detail["num_total"]) == (False, expected, 3)


def test_tiif_several_images_per_prompt_keep_their_prompt_length() -> None:
    """With multiple images per prompt, image results preserve their corresponding prompt variant labels."""
    spec = get_benchmark_spec("tiifbench")
    assert spec.process_results is not None and spec.aggregate_results is not None
    replies = ["yes\nyes\nyes", "yes\nyes\nno", "no\nno\nno", "yes\nno\nyes"]
    row = spec.process_results(_ROW_A, results=replies)
    assert [(d["variant"], d["sample"], d["num_correct"]) for d in row["variant_details"]] == [
        ("short", 0, 3),
        ("long", 0, 2),
        ("short", 1, 0),
        ("long", 1, 2),
    ]
    summary = spec.aggregate_results([row])
    assert summary["dimension_scores"]["2d_spatial_relation"]["short"]["accuracy"] == 0.5  # 3 of 6 questions
    assert (summary["overall_short"], summary["overall_long"]) == (0.5, 0.6667)


# Per item of each dimension: (correct short, correct long, questions). Chosen so that the official rounding (each
# dimension's accuracy written with 4 decimals, then averaged and printed with 4 decimals) gives other numbers than
# rounding the exact means.
_ITEMS = {
    "shape+color": [(3, 1, 4)],
    "color+texture": [(0, 1, 7)],
    "2d_spatial_relation": [(1, 3, 3)],
    "action+3d": [(1, 1, 2), (3, 3, 5), (1, 6, 6)],
    "negation": [(1, 0, 2), (2, 1, 2)],
    "numeracy+2d": [(3, 3, 5), (1, 4, 7), (0, 1, 2)],
    "comparison+3d": [(0, 5, 5), (1, 0, 2), (1, 7, 7)],
    "differentiation+2d": [(1, 4, 6), (0, 0, 3), (5, 1, 5)],
    "text": [(3, 5, 6)],
    "style": [(2, 4, 5), (3, 1, 4), (0, 2, 3)],
}
_CATEGORY_OF = {
    "shape+color": "Attribute",
    "color+texture": "Attribute",
    "2d_spatial_relation": "Relation",
    "action+3d": "Relation",
    "negation": "Reasoning",
    "numeracy+2d": "Relation_Reasoning",
    "comparison+3d": "Relation_Reasoning",
    "differentiation+2d": "Relation_Reasoning",
    "text": "Text",
    "style": "Style",
}
# What summary_dimension_results.py printed for these items (NaN: None).
_OFFICIAL_CATEGORIES = {
    "Attribute": {"short": 0.375, "long": 0.1965},
    "Relation": {"short": 0.359, "long": 0.8846},
    "Reasoning": {"short": 0.75, "long": 0.25},
    "Attribute_Relation": {"short": None, "long": None},
    "Attribute_Reasoning": {"short": None, "long": None},
    "Relation_Reasoning": {"short": 0.2857, "long": 0.5952},
    "Text": {"short": 0.5, "long": 0.8333},
    "Style": {"short": 0.4167, "long": 0.5833},
    "Real_World": {"short": None, "long": None},
}


def test_tiif_scores_are_the_official_summary_scripts_rounded_as_they_print_them() -> None:
    spec = get_benchmark_spec("tiifbench")
    assert spec.aggregate_results is not None
    rows = [
        {
            "dimension": dim,
            "category": _CATEGORY_OF[dim],
            "overall_score": 1.0,
            "num_parse_failed": 0,
            "variant_details": [
                {"variant": "short", "num_correct": short, "num_total": total, "parse_failed": False},
                {"variant": "long", "num_correct": long, "num_total": total, "parse_failed": False},
            ],
        }
        for dim, items in _ITEMS.items()
        for short, long, total in items
    ]
    summary = spec.aggregate_results(rows)

    assert {cat: {v: entry[v] for v in ("short", "long")} for cat, entry in summary["category_scores"].items()} == (
        _OFFICIAL_CATEGORIES
    )
    # Overall average score of 9 sub-attributes, as printed (the exact means round to 0.4477 and 0.5572).
    assert (summary["overall_short"], summary["overall_long"]) == (0.4477, 0.5571)
    assert summary["overall_per_variant"] == {"short": 0.4477, "long": 0.5571}
    assert summary["overall_score"] == pytest.approx((0.4477 + 0.5571) / 2)
    # result_summary.xlsx holds each dimension's accuracy with 4 decimals.
    assert summary["dimension_scores"]["color+texture"]["long"]["accuracy"] == 0.1429
    assert summary["dimension_scores"]["style"]["short"]["accuracy"] == 0.4167


def test_tiif_testmini_subset_keeps_the_rows_the_dataset_marks() -> None:
    """shi-labs/TIIF-Bench marks the 277 rows of the official data/testmini_* with testmini."""
    spec = get_benchmark_spec("tiifbench")
    assert spec.doc_to_generation_plan is not None
    testmini = {"subset": "testmini"}
    assert len(spec.doc_to_generation_plan(_ROW_A, benchmark_args=testmini)) == 2  # short and long
    assert spec.doc_to_generation_plan(_ROW_B, benchmark_args=testmini) == []
    assert len(spec.doc_to_generation_plan(_ROW_B, benchmark_args={"subset": "full"})) == 2
    assert len(spec.doc_to_generation_plan(_ROW_B)) == 2  # full set by default
    with pytest.raises(ValueError, match="subset"):
        spec.doc_to_generation_plan(_ROW_A, benchmark_args={"subset": "mini"})


def _reask_judge(attempts: Counter[str]) -> Callable[[dict[str, Any]], str]:
    """Answers by question block: row A's first reply misses a line, row C's never has one line per question.
    ``attempts`` counts the requests per block, by its first question."""

    def reply(body: dict[str, Any]) -> str:
        match = re.search(r"Questions:\n(.*?)\n\n", body["messages"][-1]["content"][0]["text"], flags=re.S)
        assert match is not None
        first_question = match.group(1).split("\n")[0]
        attempts[first_question] += 1
        if first_question == _ROW_A["yn_question_list"][0]:
            if attempts[first_question] == 1:
                return "no, missing\nno, missing"
            return "yes, a cat\nyes, a microwave\nno, beside it"
        if first_question == _ROW_C["yn_question_list"][0]:
            return "yes, a fork"
        return "yes\nyes\nyes"

    return reply


def _fixture_benchmark(tmp_path: Path) -> Path:
    """The built-in tiifbench (utils.py, benchmark.yaml) on a local copy of three dataset rows."""
    builtin = get_benchmark_spec("tiifbench").yaml_path.parent
    bench = tmp_path / "benchmarks" / "tiif_fixture"
    bench.mkdir(parents=True)
    (bench / "utils.py").write_text((builtin / "utils.py").read_text(encoding="utf-8"), encoding="utf-8")
    yaml_text = (builtin / "benchmark.yaml").read_text(encoding="utf-8")
    assert yaml_text.startswith("benchmark: tiifbench\n")
    yaml_text = yaml_text.replace("benchmark: tiifbench\n", "benchmark: tiif_fixture\n", 1)
    start = yaml_text.index("dataset:\n")
    end = yaml_text.index("\n\n", start)
    assert "path: shi-labs/TIIF-Bench" in yaml_text[start:end]
    (bench / "benchmark.yaml").write_text(yaml_text[:start] + "dataset:\n  path: data.jsonl" + yaml_text[end:],
                                          encoding="utf-8")
    rows = "".join(json.dumps(row) + "\n" for row in (_ROW_A, _ROW_B, _ROW_C))
    (bench / "data.jsonl").write_text(rows, encoding="utf-8")
    return bench


def _run(tmp_path: Path, bench: Path, judge_config: Path, extra_lines: tuple[str, ...] = ()) -> dict[str, Any]:
    launch = write_launch(
        tmp_path,
        ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
        benchmarks="tiif_fixture",
        images_per_prompt=1,
    )
    if extra_lines:
        text = launch.read_text(encoding="utf-8") + "".join(f"{line}\n" for line in extra_lines)
        launch.write_text(text, encoding="utf-8")
    run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(bench.parent)})
    eval_dir = tmp_path / "out" / "runs" / "dummy" / "none" / "tiif_fixture" / "eval"
    return json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))


def test_tiif_asks_again_until_replies_parse_and_counts_what_never_does(tmp_path: Path) -> None:
    """eval_with_vlm.py:186-219 retries unparsable replies until every reply has one yes/no answer per question,
    excluding items that never parse."""
    bench = _fixture_benchmark(tmp_path)
    attempts: Counter[str] = Counter()
    with chat_server(_reask_judge(attempts)) as judge:
        summary = _run(tmp_path, bench, judge.write_judge_config(tmp_path / "judge.yaml"))

    assert summary["num_judge_parse_failed"] == 2  # row C, short and long
    assert attempts[_ROW_C["yn_question_list"][0]] == 2 * (1 + 10)
    assert attempts[_ROW_A["yn_question_list"][0]] == 3  # both lengths, then the one that missed a line
    # 2d_spatial_relation: row A 2/3 and row B 3/3 for each length; Reasoning (row C) has no score.
    assert summary["dimension_scores"]["2d_spatial_relation"]["short"]["accuracy"] == pytest.approx(0.8333)
    assert (summary["overall_short"], summary["overall_long"]) == (0.8333, 0.8333)
    assert summary["category_scores"]["Reasoning"]["short"] is None


def test_tiif_testmini_run_judges_only_the_testmini_rows(tmp_path: Path) -> None:
    bench = _fixture_benchmark(tmp_path)
    attempts: Counter[str] = Counter()
    with chat_server(_reask_judge(attempts)) as judge:
        judge_config = judge.write_judge_config(tmp_path / "judge.yaml")
        summary = _run(tmp_path, bench, judge_config, ("  benchmark_args:", "    subset: testmini"))

    assert (summary["num_expected_samples"], summary["num_evaluated"]) == (2, 2)  # rows A and C, not B
    assert _ROW_B["yn_question_list"][0] not in attempts
    assert summary["dimension_scores"]["2d_spatial_relation"]["short"]["num_total"] == 3
