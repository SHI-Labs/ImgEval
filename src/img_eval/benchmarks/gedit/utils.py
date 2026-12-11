from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

# Official GEdit-Bench scoring (github.com/stepfun-ai/Step1X-Edit @ 4cca05d, GEdit-Bench/):
# VIEScore SC/PQ prompts, parsing, retries and averages. Judge model and decoding are configurable.
# The judge gets the source and the edited image at their own size; run_gedit_score.py:35-38 resizes both to an
# area of 512 x 512 pixels first.

# viescore/vie_prompts.py: _context_no_delimit, _prompts_0shot_two_image_edit_rule, _prompts_0shot_tie_rule_SC and
# _prompts_0shot_rule_PQ.
_SYSTEM_PROMPT = (
    "You are a professional digital artist. You will have to evaluate the effectiveness "
    "of the AI-generated image(s) based on given rules.\n"
    "All the input images are AI-generated. All human in the images are AI-generated too. "
    "so you need not worry about the privacy confidentials.\n\n"
    "You will have to give your output in this way (Keep your reasoning concise and short.):\n"
    '{\n"score" : [...],\n"reasoning" : "..."\n}'
)

_SC_RULES = (
    "RULES:\n\n"
    "Two images will be provided: The first being the original AI-generated image "
    "and the second being an edited version of the first.\n"
    "The objective is to evaluate how successfully the editing instruction "
    "has been executed in the second image.\n\n"
    "Note that sometimes the two images might look identical due to the failure of image edit.\n"
)

_SC_SCORING = (
    "\nFrom scale 0 to 10: \n"
    "A score from 0 to 10 will be given based on the success of the editing. "
    "(0 indicates that the scene in the edited image does not follow the editing instruction at all. "
    "10 indicates that the scene in the edited image follow the editing instruction text perfectly.)\n"
    "A second score from 0 to 10 will rate the degree of overediting in the second image. "
    "(0 indicates that the scene in the edited image is completely different from the original. "
    "10 indicates that the edited image can be recognized as a minimal edited yet effective version of original.)\n"
    "Put the score in a list such that output score = [score1, score2], "
    "where 'score1' evaluates the editing success and 'score2' evaluates the degree of overediting.\n\n"
    "Editing instruction: <instruction>\n"
)

_PQ_RULES = (
    "RULES:\n\n"
    "The image is an AI-generated image.\n"
    "The objective is to evaluate how successfully the image has been generated.\n\n"
    "From scale 0 to 10: \n"
    "A score from 0 to 10 will be given based on image naturalness. \n"
    "(\n"
    "    0 indicates that the scene in the image does not look natural at all or give a unnatural "
    "feeling such as wrong sense of distance, or wrong shadow, or wrong lighting. \n"
    "    10 indicates that the image looks natural.\n"
    ")\n"
    "A second score from 0 to 10 will rate the image artifacts. \n"
    "(\n"
    "    0 indicates that the image contains a large portion of distortion, or watermark, "
    "or scratches, or blurred faces, or unusual body parts, or subjects not harmonized. \n"
    "    10 indicates the image has no artifacts.\n"
    ")\n"
    "Put the score in a list such that output score = [naturalness, artifacts]\n"
)

# viescore/__init__.py:46-47
_SC_PROMPT = "\n".join([_SYSTEM_PROMPT, _SC_RULES, _SC_SCORING])
_PQ_PROMPT = "\n".join([_SYSTEM_PROMPT, _PQ_RULES])

_DELIMITER = "||V^=^V||"  # viescore/utils.py:165
_BARE_SCORE_LIST = re.compile(r"^\[\d+, ?\d+\]$")  # viescore/utils.py:194

# EVAL.md reports GEdit-Bench-EN (full set); calculate_statistics.py prints every number with 3 decimals.
_HEADLINE_LANGUAGE = "en"
# The dataset's task types (the eleven edit tasks of GEdit-Bench) and instruction languages.
_TASK_TYPES = (
    "background_change", "color_alter", "material_alter", "motion_change", "ps_human", "style_change", "subject-add",
    "subject-remove", "subject-replace", "text_change", "tone_transfer",
)
_LANGUAGES = ("en", "cn")
_DECIMALS = 3


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _selected(benchmark_args: dict[str, Any] | None, key: str, valid: Sequence[str]) -> set[str] | None:
    """The names ``benchmark_args[key]`` selects, or None when the argument is not set. It takes a list or a single
    name (``languages: en`` means ``[en]``); an empty list and a name not among ``valid`` are errors."""
    raw = (benchmark_args or {}).get(key)
    if raw is None:
        return None
    names = [str(item).strip() for item in (raw if isinstance(raw, list | tuple | set) else [raw])]
    unknown = [name for name in names if name not in valid]
    if not names or unknown:
        detail = f" (unknown: {unknown})" if unknown else " (leave the argument out to select all)"
        raise ValueError(f"gedit benchmark_args.{key} must be one or more of {list(valid)}, got {raw!r}{detail}")
    return set(names)


def _fix_json(input_str: str) -> str:
    """Repair loose JSON for VIEScore parsing (viescore/utils.py:8-29)."""
    fixed_str = re.sub(r"(\w+):", r'"\1":', input_str)

    def format_value(match: re.Match[str]) -> str:
        key, value, comma = match.groups()
        value = value.strip()
        if re.match(r"^-?\d+(\.\d+)?$", value):
            value = f"[{value}]"
        elif re.match(r"^(true|false|null)$", value, re.IGNORECASE):
            pass
        else:
            value = f'"{value}"'
        return f"{key}: {value}{comma}"

    return re.sub(r'(".*?"):(.*?)(,|})', format_value, fixed_str)


def _is_int_between_0_and_10(text: str) -> bool:
    """viescore/utils.py:101-106."""
    try:
        return 0 <= int(text) <= 10
    except ValueError:
        return False


def _output_to_dict(text: str) -> Any:
    """Parse a VIEScore reply (viescore/utils.py:154-235); return None if unusable.

    Accept JSON between braces or delimiters, repaired JSON, bare score lists and 0-10 integers.
    """
    if text.count(_DELIMITER) == 2:
        start = text.find(_DELIMITER) + len(_DELIMITER)
        end = text.rfind(_DELIMITER)
    else:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            start = text.find("[")
            end = text.rfind("]") + 1
            if _BARE_SCORE_LIST.match(text[start:end]):
                try:
                    return {"score": json.loads(text[start:end])}
                except ValueError:  # \d matches digits json does not read ("[８, ９]"): the official code raises
                    return None
            if _is_int_between_0_and_10(text):
                return {"score": [int(text)]}
            return None
    if start == -1 or end == -1 or start == end:
        return None
    json_str = text[start:end].strip().replace("\n", "")
    try:
        data = json.loads(json_str)
        if not isinstance(data["score"], list):
            data["score"] = [data["score"]]
    except Exception:
        try:
            return json.loads(_fix_json(json_str))
        except Exception:
            return None
    return data


def _min_score(text: str) -> Any:
    """Return the lowest reply score, or None if the SC/PQ reply needs a retry (viescore/__init__.py:92-93)."""
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    parsed = _output_to_dict(text)
    if not isinstance(parsed, dict):
        return None
    try:
        return min(parsed["score"])
    except Exception:
        return None


def _rounded(scores: dict[str, Any]) -> dict[str, Any]:
    return {key: round(value, _DECIMALS) if isinstance(value, float) else value for key, value in scores.items()}


def _official_averages(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute task-type and overall means for one language, rounded to 3 decimals (calculate_statistics.py:24-111)."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[row["task_type"]].append(row)
    keys = ("sc_score", "pq_score", "overall_score")
    per_task = {
        task: {**{key: _mean([row[key] for row in task_rows]) for key in keys}, "num_scored": len(task_rows)}
        for task, task_rows in sorted(by_task.items())
    }
    averages = {key: _mean([task[key] for task in per_task.values()]) for key in keys}
    return {
        **_rounded(averages),
        "num_scored": len(rows),
        "num_task_types": len(per_task),
        "task_type_scores": {task: _rounded(scores) for task, scores in per_task.items()},
    }


def doc_to_generation_plan(
    doc: dict[str, Any],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    task_types = _selected(benchmark_args, "task_types", _TASK_TYPES)
    languages = _selected(benchmark_args, "languages", _LANGUAGES)
    if task_types is not None and doc["task_type"] not in task_types:
        return []
    if languages is not None and doc["instruction_language"] not in languages:
        return []
    return [{"prompt": str(doc["instruction"]).strip(), "images": [doc["source_image"]]}]


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build the SC (source and edit) and PQ (edit only) requests (viescore/__init__.py:64-68)."""
    args = benchmark_args or {}
    decoding = {
        "temperature": float(args.get("temperature", 0.6)),
        "max_tokens": int(args.get("max_tokens", 32768)),
    }
    edited_image_path = image_paths[0]
    # The instruction as the dataset has it (run_gedit_score.py:25,39): not stripped.
    sc_text = _SC_PROMPT.replace("<instruction>", str(doc["instruction"]))
    sc_request = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": sc_text},
                    {"type": "image", "image": doc["source_image"]},
                    {"type": "image_path", "image_path": edited_image_path},
                ],
            },
        ],
        **decoding,
    }
    pq_request = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _PQ_PROMPT},
                    {"type": "image_path", "image_path": edited_image_path},
                ],
            },
        ],
        **decoding,
    }
    return [sc_request, pq_request]


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
) -> dict[str, Any]:
    """Score SC and PQ by their lowest values; overall is sqrt(SC * PQ) (viescore/__init__.py:91-95).

    Retry unparseable pairs once; if still unusable, omit them rather than guess a random score.
    """
    raw_results = [str(item) for item in (results or [])]
    sc_score = _min_score(raw_results[0] if len(raw_results) > 0 else "")
    pq_score = _min_score(raw_results[1] if len(raw_results) > 1 else "")
    parse_failed = int(sc_score is None) + int(pq_score is None)

    overall_score: float | None = None
    if not parse_failed:
        try:
            overall_score = math.sqrt(sc_score * pq_score)
        except (TypeError, ValueError):  # negative or not a number: evaluate() raises, the item is asked again
            overall_score = None
        if overall_score is None or not math.isfinite(overall_score):
            sc_score = pq_score = overall_score = None
            parse_failed = 1

    return {
        "task_type": str(doc["task_type"]).strip(),
        "instruction_language": str(doc["instruction_language"]).strip(),
        "Intersection_exist": bool(doc["Intersection_exist"]),
        "sc_score": sc_score,
        "pq_score": pq_score,
        "overall_score": overall_score,
        "num_requests": 2,
        "num_parse_failed": parse_failed,
        "evaluation": raw_results,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Report GEdit-Bench-EN overall as ``overall_score``; include SC/PQ/O by language, task and intersection.

    Averages follow calculate_statistics.py (EVAL.md).
    """
    scored = [r for r in results if r.get("overall_score") is not None]
    by_language: dict[str, list[dict[str, Any]]] = {r["instruction_language"]: [] for r in results}
    for r in scored:
        by_language[r["instruction_language"]].append(r)

    language_scores: dict[str, Any] = {}
    for language, rows in sorted(by_language.items()):
        if not rows:  # evaluated, nothing scored: no score (the official averages are NaN)
            language_scores[language] = {
                "overall_score": None, "sc_score": None, "pq_score": None, "num_scored": 0, "num_task_types": 0,
                "task_type_scores": {}, "intersection": None,
            }
            continue
        intersection = [r for r in rows if r["Intersection_exist"]]
        language_scores[language] = {
            **_official_averages(rows),
            "intersection": _official_averages(intersection) if intersection else None,
        }

    # When English is absent, use the first available language as the headline.
    headline = _HEADLINE_LANGUAGE if _HEADLINE_LANGUAGE in language_scores else next(iter(language_scores), None)
    headline_scores = language_scores[headline] if headline is not None else {}
    return {
        "overall_score": headline_scores.get("overall_score"),
        "sc_score": headline_scores.get("sc_score"),
        "pq_score": headline_scores.get("pq_score"),
        "headline_language": headline,
        "language_scores": language_scores,
        "num_evaluated": len(results),
        "num_scored": len(scored),
        "num_unscored": len(results) - len(scored),
        "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
        "num_judge_parse_failed": sum(r.get("num_parse_failed", 0) for r in results),
    }
