"""Template for adding a new benchmark's evaluation hooks.

Steps:
1. Create ``src/img_eval/benchmarks/<your_benchmark>/`` directory.
2. Copy this file into it as ``utils.py``, and ``examples/benchmark.yaml`` as ``benchmark.yaml``.
3. Implement the hooks below: ``doc_to_generation_plan`` always; the other three only for judge scoring
   (a reward-scored benchmark needs just ``doc_to_generation_plan``).

See ``docs/benchmarks.md`` for the full authoring guide.
"""

from __future__ import annotations

import re
from typing import Any


# utils.py imports nothing from img_eval (see docs/benchmarks.md), so small helpers like this one are local.
def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _parse_score(raw_text: str) -> float | None:
    """Read the first score after any ``<think>`` block in a judge response."""
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    match = re.search(r"\b(\d+(?:\.\d+)?)\b", text)
    if match:
        return float(match.group(1))
    return None


def doc_to_generation_plan(
    doc: dict[str, Any],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return a list of generation turns. Return [] to skip this document."""
    return [{"prompt": str(doc["prompt"]).strip()}]


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a judge request for the generated image."""
    args = benchmark_args or {}
    prompt = str(doc["prompt"]).strip()
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_path", "image_path": image_paths[0]},
                    {"type": "text", "text": f'Does this image match the prompt "{prompt}"? Rate 1-5.'},
                ],
            }
        ],
        "temperature": float(args.get("temperature", 0.6)),
        "max_tokens": int(args.get("max_tokens", 1024)),
    }


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
) -> dict[str, Any]:
    """Parse judge responses and compute per-sample score."""
    raw_results = results or []
    parsed_scores: list[float] = []
    parse_failures = 0

    for item in raw_results:
        score = _parse_score(str(item))
        if score is None:
            parse_failures += 1
            continue
        parsed_scores.append(score)

    return {
        "category": str(doc.get("category", "")).strip(),
        "overall_score": _mean(parsed_scores) if parsed_scores else None,
        "num_requests": len(raw_results),
        "num_parse_failed": parse_failures,
        "evaluation": raw_results,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute summary statistics across all samples."""
    scored = [r for r in results if r.get("overall_score") is not None]
    all_scores = [r["overall_score"] for r in scored]

    return {
        "overall_score": _mean(all_scores),
        "num_evaluated": len(results),
        "num_scored": len(scored),
        "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
        "num_judge_parse_failed": sum(r.get("num_parse_failed", 0) for r in results),
    }
