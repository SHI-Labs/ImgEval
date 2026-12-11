"""Golden-test benchmark: multi-turn editing where every turn after the first edits the previous output."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from img_eval.runtime_types import PreviousTurnOutput

_IMAGES = Path(__file__).resolve().parent / "images"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _parse_score(text: str) -> float | None:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    match = re.search(r"\b([1-5])\b", text)
    return float(match.group(1)) if match else None


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    turns = [str(turn) for turn in doc["turns"]]
    plan: list[dict[str, Any]] = [{"prompt": turns[0], "images": [str(_IMAGES / doc["image"])]}]
    plan.extend({"prompt": turn, "images": [PreviousTurnOutput()]} for turn in turns[1:])
    return plan


def process_request(doc: dict[str, Any], image_paths: list[str]) -> dict[str, Any]:
    steps = " then ".join(f'"{turn}"' for turn in doc["turns"])
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Rate from 1 to 5 how well the final image applies {steps}."},
                    {"type": "image_path", "image_path": str(_IMAGES / doc["image"])},
                    {"type": "image_path", "image_path": image_paths[-1]},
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
