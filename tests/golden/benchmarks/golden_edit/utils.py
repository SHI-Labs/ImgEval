"""Golden-test benchmark: single-turn image editing from local source images.

Uses the local-file dataset form (`path: data.jsonl`) and returns image paths relative to this directory.
"""

from __future__ import annotations

import re
from typing import Any


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _parse_score(text: str) -> float | None:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    match = re.search(r"\b([1-5])\b", text)
    return float(match.group(1)) if match else None


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"prompt": doc["instruction"], "images": [f"images/{doc['image']}"]}]


def process_request(doc: dict[str, Any], image_paths: list[str]) -> dict[str, Any]:
    question = f'Rate from 1 to 5 how well the edit follows the instruction "{doc["instruction"]}".'
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_path", "image_path": f"images/{doc['image']}"},
                    {"type": "image_path", "image_path": image_paths[0]},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 16,
    }


def process_results(doc: dict[str, Any], results: list[Any] | None = None) -> dict[str, Any]:
    raw = [str(item) for item in results or []]
    scores = [score for score in (_parse_score(text) for text in raw) if score is not None]
    return {
        "category": doc["category"],
        "overall_score": _mean(scores) if scores else None,
        "num_requests": len(raw),
        "num_parse_failed": len(raw) - len(scores),
        "evaluation": raw,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [result for result in results if result["overall_score"] is not None]
    by_category: dict[str, list[float]] = {}
    for result in scored:
        by_category.setdefault(result["category"], []).append(result["overall_score"])
    return {
        "overall_score": _mean([result["overall_score"] for result in scored]),
        "category_scores": {name: _mean(values) for name, values in sorted(by_category.items())},
        "num_evaluated": len(results),
        "num_judge_requests": sum(result["num_requests"] for result in results),
        "num_judge_parse_failed": sum(result["num_parse_failed"] for result in results),
    }
