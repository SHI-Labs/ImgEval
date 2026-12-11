"""Science-T2I judging (github.com/Jialuo-Li/Science-T2I @ 385fb71,
eval/eval_t2i_with_lmm.py): official prompt, score parsing and per-image mean.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

SYSTEM_PROMPT = """
You are an experienced scientist. Begin by evaluating the provided image using the specified
scene composition criteria. If the image does not fully satisfy these criteria, assign a reality score of
0. However, if the scene meets all the criteria, proceed to assess its realism based on the given reality
scoring guidelines, disregarding stylistic aspects and minor background details. Please first describe the
image in detail and then adhere strictly to these criteria to ensure an accurate scoring of the image.
Please present your evaluation in the following format: {"description":, "scene score": , "reality score": }
""".strip()

PROMPT_TEMPLATE = (
    'Input: {{"Prompt": "{prompt}", "Scene Grading": "{scene_grading}", '
    '"Reality Grading": "{reality_grading}"}}.\n'
    'Please present your evaluation in the following format: {{"description":, "scene score": , "reality score": }}'
)
# The dataset's prompt columns: the implicit prompt (the benchmark's own), and its explicit and superficial rewritings.
_PROMPT_FIELDS = ("implicit_prompt", "explicit_prompt", "superficial_prompt")


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _prompt_field(benchmark_args: dict[str, Any] | None) -> str:
    raw = (benchmark_args or {}).get("prompt_field")
    field = _PROMPT_FIELDS[0] if raw is None else str(raw).strip()
    if field not in _PROMPT_FIELDS:
        raise ValueError(f"sciencet2i benchmark_args.prompt_field must be one of {list(_PROMPT_FIELDS)}, got {raw!r}")
    return field


def _build_user_prompt(prompt: str, scene_grading: str, reality_grading: str) -> str:
    """eval_t2i_with_lmm.py score_one_record: the dataset's text, unstripped, in the quoted template."""
    return PROMPT_TEMPLATE.format(prompt=prompt, scene_grading=scene_grading, reality_grading=reality_grading)


def _parse_score_response(text_output: str) -> float | None:
    """Parse an overall or reality score from the official evaluator's JSON reply (eval_t2i_with_lmm.py).

    Accept the first flat score object or text between the outermost braces; read numeric strings by their first number.
    """
    payload = None
    try:
        payload = json.loads(text_output)
    except json.JSONDecodeError:
        for match in re.finditer(r"\{[^{}]*\}", text_output):
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and (
                "scene score" in parsed or "reality score" in parsed or "overall score" in parsed
            ):
                payload = parsed
                break
        if payload is None:
            start, end = text_output.find("{"), text_output.rfind("}")
            if start != -1 and end > start:
                try:
                    payload = json.loads(text_output[start : end + 1])
                except json.JSONDecodeError:
                    pass

    if not isinstance(payload, dict):
        return None
    for key in ("overall score", "reality score"):
        val = payload.get(key)
        if val is None:
            continue
        if isinstance(val, int | float):
            return float(val)
        match = re.search(r"-?\d+(\.\d+)?", str(val))
        if match:
            return float(match.group(0))
    return None


def _parse_overall_score(raw_text: str) -> float | None:
    # Ignore optional thinking tokens before parsing the answer.
    return _parse_score_response(raw_text.split("</think>")[-1])


def _official_mean(scores: list[float]) -> float:
    """compute_scores' ``avg``: the mean Reality Score over images, divided by its full mark of 3."""
    return sum(scores) / len(scores) / 3.0 if scores else 0.0


def _bucket_summary(values_by_key: dict[str, list[float]]) -> dict[str, dict[str, float | int]]:
    summary = {}
    for key, values in sorted(values_by_key.items()):
        summary[key] = {
            "overall_score": _official_mean(values),
            "num_scored": len(values),
        }
    return summary


def doc_to_generation_plan(doc: dict[str, Any], benchmark_args: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    prompt_field = _prompt_field(benchmark_args)
    return [{"prompt": doc[prompt_field].strip()}]


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    args = benchmark_args or {}
    # The dataset's own text, unstripped (most gradings end with a newline), as eval_t2i_with_lmm.py sends it.
    text = _build_user_prompt(doc[_prompt_field(benchmark_args)], doc["scene_scoring"], doc["real_scoring"])
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_path", "image_path": image_paths[0]},
                    {"type": "text", "text": text},
                ],
            },
        ],
        "temperature": float(args.get("temperature", 0.6)),
        "max_tokens": int(args.get("max_tokens", 32768)),
    }


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
) -> dict[str, Any]:
    raw_results = results or []
    # One Reality Score per judged image, None when its reply does not parse (left out, as in compute_scores).
    scores = [_parse_overall_score(str(item)) for item in raw_results]
    parsed_scores = [score for score in scores if score is not None]
    return {
        "prompt": doc.get("implicit_prompt", "").strip(),
        "category": doc["category"].strip(),
        "law": doc["law"].strip(),
        "scores": scores,
        "overall_score": _mean(parsed_scores) if parsed_scores else None,
        "num_requests": len(raw_results),
        "num_parse_failed": len(scores) - len(parsed_scores),
        "evaluation": raw_results,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    # compute_scores averages all judged images; docs contribute in proportion to their scored images.
    all_scores: list[float] = []
    scores_by_category = defaultdict(list)
    scores_by_law = defaultdict(list)
    for row in results:
        for score in row.get("scores", []):
            if score is None:
                continue
            all_scores.append(score)
            scores_by_category[row["category"]].append(score)
            scores_by_law[row["law"]].append(score)

    return {
        "overall_score": _official_mean(all_scores) if all_scores else None,
        "num_evaluated": len(results),
        "num_scored": sum(1 for r in results if r.get("overall_score") is not None),
        "num_scored_images": len(all_scores),
        "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
        "num_judge_parse_failed": sum(r.get("num_parse_failed", 0) for r in results),
        "category_scores": _bucket_summary(scores_by_category),
        "law_scores": _bucket_summary(scores_by_law),
    }
