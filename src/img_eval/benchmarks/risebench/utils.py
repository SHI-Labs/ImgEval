from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

# Official RISEBench scoring (github.com/PhoenixZ810/RISEBench @ aac4c6f, RISEBench/gpt_eval.py;
# completion rule @ ce8cba3): dimension requests, weighting and Accuracy. Judge settings are configurable.
# gpt_eval.py tests pandas row membership (:200, :289), which checks column presence rather than values;
# select prompts and consistency-free weights from the dataset fields instead.
# Official GPT-4.1 uses temperature 0, max_tokens 4096 and image_size 768 (gpt_eval.py:38); the judge here gets each
# image at its own size.

_LOGICAL = "logical_reasoning"
_CATEGORIES = ("temporal_reasoning", "causal_reasoning", "spatial_reasoning", _LOGICAL)

# gpt_eval.py:264,275
_FINAL_SCORE = re.compile(r"\*?\*?Final Score\*?\*?:?\s*([\d*\s,\n]*)", re.IGNORECASE)
_FINAL_SCORES = re.compile(r"\*?\*?Final Scores\*?\*?:?\s*([\d*\s,\n]*)", re.IGNORECASE)

# gpt_eval.py:493-500: the official table's dimension rows, overall and per category.
_DIMENSIONS = (
    ("Reasoning", "reasoning"),
    ("ApprConsistency", "appr_consistency"),
    ("VisualPlausibility", "visual_plausibility"),
)


def _mean(values: list[float]) -> float | None:
    """pandas' Series.mean(): NaN (None here) for no values."""
    return sum(values) / len(values) if values else None


def _selected(benchmark_args: dict[str, Any] | None, key: str, valid: Sequence[str]) -> set[str] | None:
    """The names ``benchmark_args[key]`` selects, or None when the argument is not set. It takes a list or a single
    name (``subsets: x`` means ``[x]``); an empty list and a name not among ``valid`` are errors."""
    raw = (benchmark_args or {}).get(key)
    if raw is None:
        return None
    names = [str(item).strip() for item in (raw if isinstance(raw, list | tuple | set) else [raw])]
    unknown = [name for name in names if name not in valid]
    if not names or unknown:
        detail = f" (unknown: {unknown})" if unknown else " (leave the argument out to select all)"
        raise ValueError(f"risebench benchmark_args.{key} must be one or more of {list(valid)}, got {raw!r}{detail}")
    return set(names)


def _percent(score: float | None) -> float | None:
    """gpt_eval.py:502-503 trans_to_percent."""
    return None if score is None else 25 * (score - 1)


def _extract(answer: str) -> list[int] | None:
    """Parse numbers from the first "Final Score" match, else "Final Scores" (gpt_eval.py:263-285)."""
    numbers: list[int] = []
    matches = _FINAL_SCORE.findall(answer)
    if matches:
        for match in matches:
            extracted = re.findall(r"\d+", match.replace("\n", " "))
            if extracted:
                numbers.extend(map(int, extracted))
                break
        if numbers:
            return numbers
    matches = _FINAL_SCORES.findall(answer)
    numbers = []
    if matches:
        for match in matches:
            extracted = re.findall(r"\d+", match.replace("\n", " "))
            if extracted:
                numbers.extend(map(int, extracted))
                break
        return numbers
    return None


def _official_dimensions(
    category: str,
    consistency_free: bool,
    extracted: dict[str, list[int] | None],
) -> tuple[Any, Any, Any, bool]:
    """Read consistency, reasoning and plausibility by position in judge order (gpt_eval.py:377-463).

    Logical 0/1 answers map to 1/5; a missing score leaves all three dimensions empty.
    """
    consistency, reasoning, quality = extracted["consistency"], extracted["reasoning"], extracted["quality"]
    if consistency_free:
        needed, joined = (reasoning, quality), [None, *(reasoning or []), *(quality or [])]
    elif category == _LOGICAL:
        needed, joined = (consistency, reasoning), [*(consistency or []), *(reasoning or [])]
    else:
        needed, joined = (consistency, reasoning, quality), [*(consistency or []), *(reasoning or []), *(quality or [])]
    if not all(needed):
        return None, None, None, True
    if len(joined) == 3:
        return joined[0], joined[1], joined[2], True
    if len(joined) == 2:
        return 4 * min(joined[0], 1) + 1, 4 * min(joined[1], 1) + 1, None, True
    # For unexpected answer counts, use each reply's first number and report num_unaligned_scores.
    first = [numbers[0] if numbers else None for numbers in (consistency, reasoning, quality)]
    if category == _LOGICAL:
        return 4 * min(first[0], 1) + 1, 4 * min(first[1], 1) + 1, None, False
    return first[0], first[1], first[2], False


def _official_score(
    category: str, consistency_free: bool, consistency: Any, reasoning: Any, plausibility: Any
) -> float | None:
    """gpt_eval.py:287-299 calculate_score: 0.3 * consistency + 0.5 * reasoning + 0.2 * plausibility; a consistency-free
    item 0.2 * plausibility + 0.8 * reasoning; logical 0.3 * consistency + 0.7 * reasoning. Reasoning 1 halves the
    score, not below 1."""
    if category == _LOGICAL:
        if consistency is None or reasoning is None:
            return None
        score = 0.3 * consistency + 0.7 * reasoning
    elif consistency_free:
        if reasoning is None or plausibility is None:
            return None
        score = 0.2 * plausibility + 0.8 * reasoning
    else:
        if consistency is None or reasoning is None or plausibility is None:
            return None
        score = 0.3 * consistency + 0.5 * reasoning + 0.2 * plausibility
    if reasoning == 1:
        score = max(score * 0.5, 1.0)
    return score


def _official_completion(
    category: str, consistency_free: bool, consistency: Any, reasoning: Any, plausibility: Any
) -> int:
    """gpt_eval.py:301-323 calculate_completion (ce8cba3): every judged dimension at 5 (a consistency-free item:
    reasoning and plausibility); an empty dimension is not 5."""
    if category == _LOGICAL:
        return int(consistency == 5 and reasoning == 5)
    if consistency_free:
        return int(reasoning == 5 and plausibility == 5)
    return int(consistency == 5 and reasoning == 5 and plausibility == 5)


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """One row of the official table (gpt_eval.py:484-491,523-528): Accuracy, Score-Origin, Score-Percentage."""
    scores = [row["score"] for row in rows if row["score"] is not None]
    score_origin = _mean(scores)
    return {
        "accuracy": _mean([float(row["complete"]) for row in rows]),
        "score_origin": score_origin,
        "score_percentage": _percent(score_origin),
        "num_evaluated": len(rows),
        "num_scored": len(scores),
    }


def _dimension_scores(rows: list[dict[str, Any]], names: tuple[str, ...]) -> dict[str, Any]:
    """gpt_eval.py:493-500: each dimension's mean over the rows that have it, and its percentage."""
    scores = {}
    for name, key in _DIMENSIONS:
        if name in names:
            origin = _mean([row[key] for row in rows if row[key] is not None])
            scores[name] = {"score_origin": origin, "score_percentage": _percent(origin)}
    return scores


def doc_to_generation_plan(
    doc: dict[str, Any],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    selected = _selected(benchmark_args, "subsets", _CATEGORIES)
    if selected is not None and str(doc["subset"]).strip() not in selected:
        return []
    prompt = str(doc["prompt"]).strip()
    return [{"prompt": prompt, "images": [doc["source_image"]]}]


def process_request(
    doc: dict[str, Any], image_paths: list[str], benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """gpt_eval.py:152-260 eval_vanilla: consistency (prompt, original or reference image, output), reasoning (prompt,
    the reference or original image where the item needs it, output) and plausibility (prompt, output), each a request
    the dataset row has a prompt for (``{dim}_prompt``, ``{dim}_ref_key``)."""
    output_image_path = image_paths[0]
    args = benchmark_args or {}
    temperature = float(args.get("temperature", 0.6))
    max_tokens = int(args.get("max_tokens", 32768))
    requests: list[dict[str, Any]] = []

    for dimension in ("consistency", "reasoning", "quality"):
        prompt = doc.get(f"{dimension}_prompt", "")
        if not prompt:
            continue
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        ref_key = doc.get(f"{dimension}_ref_key", "")
        if ref_key:
            content.append({"type": "image", "image": doc[ref_key]})
        content.append({"type": "image_path", "image_path": output_image_path})
        requests.append({
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        })

    return requests


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
) -> dict[str, Any]:
    """The sample's dimensions, weighted score and completion as gpt_eval.py computes them. ``overall_score`` is the
    completion (1.0 or 0.0): a reply without a score leaves the sample incomplete, counted in Accuracy as the official
    script counts it."""
    raw_results = [str(item) for item in (results or [])]
    category = str(doc["subset"]).strip()

    judges: dict[str, str | None] = {}
    cursor = 0
    for dimension in ("consistency", "reasoning", "quality"):
        if not doc.get(f"{dimension}_prompt", ""):
            judges[dimension] = None
            continue
        judges[dimension] = raw_results[cursor] if cursor < len(raw_results) else ""
        cursor += 1

    def _judge_text(text: str) -> str:
        return text.split("</think>")[-1].strip() if "</think>" in text else text

    extracted = {dimension: None if text is None else _extract(_judge_text(text)) for dimension, text in judges.items()}
    # gpt_eval.py:205-207: a temporal, causal or spatial item without a consistency judge is consistency-free.
    consistency_free = category != _LOGICAL and judges["consistency"] is None
    consistency, reasoning, plausibility, aligned = _official_dimensions(category, consistency_free, extracted)
    score = _official_score(category, consistency_free, consistency, reasoning, plausibility)
    complete = _official_completion(category, consistency_free, consistency, reasoning, plausibility)

    return {
        "subset": category,
        "subtask": str(doc.get("subtask") or ""),
        "judge_cons": judges["consistency"],
        "judge_reas": judges["reasoning"],
        "judge_qua": judges["quality"],
        "appr_consistency": consistency,
        "reasoning": reasoning,
        "visual_plausibility": plausibility,
        "score": score,
        "score_percentage": _percent(score),
        "complete": complete,
        "overall_score": float(complete),
        "consistency_free": consistency_free,
        "scores_aligned": aligned,
        "manual_review_required": False,
        "num_requests": cursor,
        "num_parse_failed": sum(1 for d, text in judges.items() if text is not None and not extracted[d]),
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Report Accuracy as ``overall_score``; include weighted Score-Origin and Score-Percentage
    by category, subtask and dimension (gpt_eval.py:504-517). The official script does not round.
    """
    overall = _summary(results)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        by_category[row["subset"]].append(row)

    category_scores = {}
    dimension_scores = {"overall": _dimension_scores(results, ("Reasoning", "ApprConsistency", "VisualPlausibility"))}
    for category in [c for c in _CATEGORIES if c in by_category] + sorted(set(by_category) - set(_CATEGORIES)):
        rows = by_category[category]
        category_scores[category] = _summary(rows)
        names = ("Reasoning", "ApprConsistency") if category == _LOGICAL else (
            "Reasoning", "ApprConsistency", "VisualPlausibility"
        )
        dimension_scores[category] = _dimension_scores(rows, names)
    by_subtask: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        if row.get("subtask"):
            by_subtask[row["subtask"]].append(row)

    return {
        "overall_score": overall["accuracy"],
        "score_origin": overall["score_origin"],
        "score_percentage": overall["score_percentage"],
        "category_scores": category_scores,
        "subtask_scores": {name: _summary(rows) for name, rows in sorted(by_subtask.items())},
        "dimension_scores": dimension_scores,
        "num_evaluated": len(results),
        "num_scored": overall["num_scored"],
        "num_unscored": len(results) - overall["num_scored"],
        "num_unaligned_scores": sum(1 for row in results if not row["scores_aligned"]),
        "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
        "num_judge_parse_failed": sum(r.get("num_parse_failed", 0) for r in results),
    }
