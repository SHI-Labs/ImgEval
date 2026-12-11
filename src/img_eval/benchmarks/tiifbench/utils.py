# ruff: noqa: E501
"""TIIF-Bench v1 scoring (github.com/A113N-W3I/TIIF-Bench @ cca586f, eval/eval_with_vlm.py,
eval/summary_results.py and eval/summary_dimension_results.py).

Uses official requests, yes/no parsing and rounded dimension, category and short/long overall scores;
the judge and decoding are configurable.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

_EVAL_SYSTEM_PROMPT = "You are a professional image critic."  # eval_with_vlm.py:80

# Keep template boundary newlines (eval_with_vlm.py:12-56); format_questions_prompt (:103-108)
# inserts stripped questions at ##YNQuestions##.
_QUESTIONS_PLACEHOLDER = "##YNQuestions##"
_EVAL_USER_PROMPTS = [
    '''
You are tasked with conducting a careful examination of the provided image. Based on the content of the image, please answer the following yes or no questions:

Questions:
##YNQuestions##

Note that:
1. Each answer should be on a separate line, starting with "yes" or "no", followed by the reason.
2. The order of answers must correspond exactly to the order of the questions.
3. Each question must have only one answer.
4. Directly return the answers to each question, without any additional content.
5. Each answer must be on its own line!
6. Make sure the number of output answers equal to the number of questions!
''',
    '''
You are tasked with conducting a careful examination of the image. Based on the content of the image, please answer the following yes or no questions:

Questions:
##YNQuestions##

Note that:
Each answer should be on a separate line, starting with "yes" or "no", followed by the reason.
The order of answers must correspond exactly to the order of the questions.
Each question must have only one answer. Output one answer if there is only one question.
Directly return the answers to each question, without any additional content.
Each answer must be on its own line!
Make sure the number of output answers equal to the number of questions!
''',
    '''
You are tasked with carefully examining the provided image and answering the following yes or no questions:

Questions:
##YNQuestions##

Instructions:

1. Answer each question on a separate line, starting with "yes" or "no", followed by a brief reason.
2. Maintain the exact order of the questions in your answers.
3. Provide only one answer per question.
4. Return only the answers—no additional commentary.
5. Each answer must be on its own line.
6. Ensure the number of answers matches the number of questions.
''',
]

# Category and dimension order follows summary_dimension_results.py:30-46,77-87 for averaging.
_CATEGORY_DIMENSIONS = {
    "Attribute": ["shape+color", "color+texture", "texture+color", "shape+texture"],
    "Relation": ["2d_spatial_relation", "3d_spatial_relation", "action+2d", "action+3d"],
    "Reasoning": ["numeracy", "negation", "differentiation", "comparison"],
    "Attribute_Relation": ["action+color", "action+texture", "color+2d", "color+3d", "shape+2d", "shape+3d", "texture+2d", "texture+3d"],
    "Attribute_Reasoning": ["numeracy+color", "numeracy+texture", "comparison+color", "comparison+texture", "differentiation+color", "differentiation+texture", "negation+color", "negation+texture"],
    "Relation_Reasoning": ["numeracy+2d", "numeracy+3d", "comparison+2d", "comparison+3d", "differentiation+2d", "differentiation+3d", "negation+2d", "negation+3d"],
    "Text": ["text"],
    "Style": ["style"],
    "Real_World": ["real_world"],
}
_CATEGORIES = list(_CATEGORY_DIMENSIONS)
_DIMENSIONS = [dimension for dimensions in _CATEGORY_DIMENSIONS.values() for dimension in dimensions]
_LEVELS = ("basic", "advanced", "designer")
_PROMPT_VARIANTS = ("short", "long", "both")

# testmini: the 277 rows of the official data/testmini_* (the TIIF-Bench paper's main table and the leaderboard), which
# shi-labs/TIIF-Bench marks with its testmini column.
_SUBSETS = ("full", "testmini")


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _selected(benchmark_args: dict[str, Any] | None, key: str, valid: Sequence[str]) -> set[str] | None:
    """The names ``benchmark_args[key]`` selects, or None when the argument is not set. It takes a list or a single
    name (``levels: basic`` means ``[basic]``); an empty list and a name not among ``valid`` are errors."""
    raw = (benchmark_args or {}).get(key)
    if raw is None:
        return None
    names = [str(item).strip() for item in (raw if isinstance(raw, list | tuple | set) else [raw])]
    unknown = [name for name in names if name not in valid]
    if not names or unknown:
        detail = f" (unknown: {unknown})" if unknown else " (leave the argument out to select all)"
        raise ValueError(f"tiifbench benchmark_args.{key} must be one or more of {list(valid)}, got {raw!r}{detail}")
    return set(names)


def _prompt_variant(benchmark_args: dict[str, Any] | None) -> str:
    raw = (benchmark_args or {}).get("prompt_variant")
    variant = "both" if raw is None else str(raw).strip().lower()
    if variant not in _PROMPT_VARIANTS:
        raise ValueError(
            f"tiifbench benchmark_args.prompt_variant must be one of {list(_PROMPT_VARIANTS)}, got {raw!r}"
        )
    return variant


def _variants(benchmark_args: dict[str, Any] | None) -> list[str]:
    variant = _prompt_variant(benchmark_args)
    return ["short", "long"] if variant == "both" else [variant]


def _subset(benchmark_args: dict[str, Any] | None) -> str:
    raw = (benchmark_args or {}).get("subset")
    subset = "full" if raw is None else str(raw).strip().lower()
    if subset not in _SUBSETS:
        raise ValueError(f"tiifbench benchmark_args.subset must be one of {list(_SUBSETS)}, got {raw!r}")
    return subset


def _extract_yes_no(raw_text: str, num_questions: int) -> list[str]:
    """eval_with_vlm.py:164-175: every line that starts with yes/no is an answer; the count must match the questions."""
    lines = [line.strip() for line in raw_text.strip().split("\n") if line.strip()]
    preds = []
    for line in lines:
        m = re.match(r"^(yes|no)\b", line, flags=re.IGNORECASE)
        if m:
            preds.append(m.group(1).lower())
    if len(preds) != num_questions:
        return []
    return preds


def _written(value: float) -> float:
    """summary_results.py:142 writes each dimension's accuracy as f"{x:.4f}"; summary_dimension_results.py reads it."""
    return float(f"{value:.4f}")


def _printed(value: float | None) -> float | None:
    """The DataFrame.round(4) of summary_dimension_results.py's printouts (:74, :111)."""
    return None if value is None else float(np.round(value, 4))


def _row_mean(values: list[float]) -> float:
    """DataFrame.mean(axis=1) over a category's columns (:58-67): summed left to right."""
    total = 0.0
    for value in values:
        total += value
    return total / len(values)


def _series_mean(values: list[float | None]) -> float | None:
    """pandas Series.mean(skipna=True) of the nine category scores (:105-106): missing ones count as 0 in numpy's sum
    and are left out of the count."""
    count = sum(value is not None for value in values)
    if count == 0:
        return None
    filled = np.array([0.0 if value is None else value for value in values], dtype=np.float64)
    return float(np.add.reduce(filled)) / count


def doc_to_generation_plan(
    doc: dict[str, Any],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    subset = _subset(benchmark_args)
    dimensions = _selected(benchmark_args, "dimensions", _DIMENSIONS)
    levels = _selected(benchmark_args, "levels", _LEVELS)
    variant = _prompt_variant(benchmark_args)
    if subset == "testmini" and not doc["testmini"]:
        return []
    if dimensions is not None and doc["dimension"] not in dimensions:
        return []
    if levels is not None and doc["level"] not in levels:
        return []

    plan: list[dict[str, Any]] = []
    if variant in ("short", "both"):
        plan.append({"prompt": str(doc["short_description"]).strip()})
    if variant in ("long", "both"):
        plan.append({"prompt": str(doc["long_description"]).strip()})
    return plan


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> dict[str, Any] | list[dict[str, Any]]:
    formatted_questions = "\n".join(q.strip() for q in doc["yn_question_list"])
    args = benchmark_args or {}

    requests = []
    for img_path in image_paths:
        requests.append({
            "messages": [
                {
                    "role": "system",
                    "content": _EVAL_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": random.choice(_EVAL_USER_PROMPTS).replace(_QUESTIONS_PLACEHOLDER, formatted_questions)},
                        {"type": "image_path", "image_path": img_path},
                    ],
                },
            ],
            "temperature": float(args.get("temperature", 0.6)),
            "max_tokens": int(args.get("max_tokens", 32768)),
        })

    if len(requests) == 1:
        return requests[0]
    return requests


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
    benchmark_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw_results = results or []
    gt_answers = [a.strip().lower() for a in doc["yn_answer_list"]]
    num_questions = len(gt_answers)
    # The replies come per image (sample) and, within it, in plan order: short then long (prompt_variant: both).
    variants = _variants(benchmark_args)

    variant_details: list[dict[str, Any]] = []
    parse_failures = 0
    for idx, item in enumerate(raw_results):
        raw_text = str(item)
        if "</think>" in raw_text:  # a reasoning judge's thoughts are not answers
            raw_text = raw_text.split("</think>")[-1].strip()
        preds = _extract_yes_no(raw_text, num_questions)
        label = variants[idx % len(variants)]
        sample = idx // len(variants)
        if not preds:
            parse_failures += 1
            variant_details.append({"variant": label, "sample": sample, "accuracy": None, "num_correct": 0, "num_total": num_questions, "parse_failed": True})
            continue
        correct = sum(1 for p, g in zip(preds, gt_answers) if p == g)
        variant_details.append({
            "variant": label,
            "sample": sample,
            "accuracy": correct / num_questions,
            "num_correct": correct,
            "num_total": num_questions,
            "parse_failed": False,
        })

    accuracies = [v["accuracy"] for v in variant_details if v["accuracy"] is not None]

    return {
        "dimension": str(doc["dimension"]).strip(),
        "level": str(doc["level"]).strip(),
        "category": str(doc.get("category", "")).strip(),
        "overall_score": _mean(accuracies) if accuracies else None,
        "num_questions": num_questions,
        "num_requests": len(raw_results),
        "num_parse_failed": parse_failures,
        # eval_with_vlm.py asks again only for the reply that did not parse; the other prompt length's reply is kept.
        "retry_request_indices": [i for i, detail in enumerate(variant_details) if detail["parse_failed"]],
        "variant_details": variant_details,
        "evaluation": raw_results,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    # summary_results.py:79-99: per dimension and prompt length, correct answers / questions over all its items.
    dim_var_correct: dict[tuple[str, str], int] = defaultdict(int)
    dim_var_total: dict[tuple[str, str], int] = defaultdict(int)
    var_correct: dict[str, int] = defaultdict(int)
    var_total: dict[str, int] = defaultdict(int)
    cat_dims: dict[str, list[str]] = {cat: list(dims) for cat, dims in _CATEGORY_DIMENSIONS.items()}

    for row in results:
        dim = row["dimension"]
        cat = row.get("category", "")
        if cat and dim not in cat_dims.setdefault(cat, []):
            cat_dims[cat].append(dim)  # not in the official groups (no TIIF-Bench row): scored in its own category
        for vd in row.get("variant_details", []):
            if vd.get("parse_failed"):
                continue
            v = vd["variant"]
            dim_var_correct[(dim, v)] += vd["num_correct"]
            dim_var_total[(dim, v)] += vd["num_total"]
            var_correct[v] += vd["num_correct"]
            var_total[v] += vd["num_total"]

    variants = sorted(set(var_total))
    variant_scores = {
        v: {"accuracy": var_correct[v] / var_total[v] if var_total[v] else 0.0, "num_correct": var_correct[v], "num_total": var_total[v]}
        for v in variants
    }

    # Accuracies as result_summary.xlsx holds them (4 decimals); the raw ratio is kept next to them.
    written: dict[tuple[str, str], float] = {}
    dimension_scores: dict[str, dict[str, Any]] = {}
    for dim in sorted({dim for dim, _ in dim_var_total}):
        dim_entry: dict[str, Any] = {}
        for v in variants:
            total = dim_var_total.get((dim, v), 0)
            exact = dim_var_correct[(dim, v)] / total if total else None
            if exact is not None:
                written[(dim, v)] = _written(exact)
            dim_entry[v] = {"accuracy": written.get((dim, v)), "accuracy_unrounded": exact, "num_correct": dim_var_correct[(dim, v)], "num_total": total}
        dimension_scores[dim] = dim_entry

    # summary_dimension_results.py: a category is the mean of its dimensions' written accuracies (skipping those
    # without items); overall-short / overall-long are the mean of the categories that have a score.
    category_scores: dict[str, dict[str, Any]] = {}
    category_unrounded: dict[str, dict[str, float | None]] = {}
    for cat, dims in cat_dims.items():
        present_dims = [d for d in dims if any((d, v) in written for v in variants)]
        entry: dict[str, Any] = {"num_dimensions": len(present_dims)}
        unrounded: dict[str, float | None] = {}
        for v in variants:
            values = [written[(d, v)] for d in dims if (d, v) in written]
            unrounded[v] = _row_mean(values) if values else None  # NaN in the official printout
            entry[v] = _printed(unrounded[v])
        category_scores[cat] = entry
        category_unrounded[cat] = unrounded

    overall_unrounded = {v: _series_mean([category_unrounded[cat][v] for cat in _CATEGORIES]) for v in variants}
    overall_per_variant = {v: _printed(value) for v, value in overall_unrounded.items()}

    # Overall is the mean of the official short and long scores; report the sole length when only one is judged.
    printed = [value for value in overall_per_variant.values() if value is not None]
    num_unparsed = sum(r.get("num_parse_failed", 0) for r in results)
    return {
        "overall_score": _mean(printed) if printed else None,
        "overall_short": overall_per_variant.get("short"),
        "overall_long": overall_per_variant.get("long"),
        "num_evaluated": len(results),
        "num_scored": sum(1 for r in results if r.get("overall_score") is not None),
        "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
        # Replies still without one yes/no per question after the re-asks (judge_parse_retry_max_rounds): left out.
        "num_judge_parse_failed": num_unparsed,
        "variant_scores": variant_scores,
        "overall_per_variant": overall_per_variant,
        "category_scores": category_scores,
        "dimension_scores": dimension_scores,
        "unrounded": {"overall_per_variant": overall_unrounded, "category_scores": category_unrounded},
    }
