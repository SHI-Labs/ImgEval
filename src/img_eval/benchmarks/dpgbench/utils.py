from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

# The official evaluation is ELLA's dpg_bench/compute_dpg_bench.py (github.com/TencentQQGYLab/ELLA @ 3c228f1), which
# asks an mPLUG-large VQA model; here a chat judge answers the same questions, scored the same way.
_VQA_SUFFIX = " Please answer yes or no."


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _parse_yes(response: str) -> float | None:
    text = response.strip().lower()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    if re.search(r"\byes\b", text):
        return 1.0
    if re.search(r"\bno\b", text):
        return 0.0
    return None


def _parse_dependencies(dep_str: str) -> list[int]:
    """Parse comma-separated parent proposition IDs; omit 0."""
    parts = [p.strip() for p in str(dep_str).split(",") if p.strip()]
    return [int(p) for p in parts if p != "0"]


def _l2_category(question: dict[str, Any]) -> str:
    # compute_dpg_bench.py:209: the csv's tuple up to its "(", e.g. "entity - whole" or "global -"
    return str(question["tuple"]).split("(")[0].strip()


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"prompt": str(doc["prompt"]).strip()}]


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One judge request per VQA question, ordered by proposition_id."""
    args = benchmark_args or {}
    temperature = float(args.get("temperature", 0.0))
    max_tokens = int(args.get("max_tokens", 32768))
    image_path = image_paths[0]

    questions = sorted(doc["questions"], key=lambda q: q["proposition_id"])
    requests = []
    for q in questions:
        requests.append({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_path", "image_path": image_path},
                        {"type": "text", "text": str(q["question"]) + _VQA_SUFFIX},
                    ],
                },
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        })
    return requests


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
    image_paths_by_sample: list[list[str]] | None = None,
) -> dict[str, Any]:
    """Score each image like compute_dpg_bench.py scores one cell of its 2x2 grid, and average the images."""
    replies = [str(item) for item in (results or [])]
    item_id = str(doc["item_id"])
    questions = sorted(doc["questions"], key=lambda q: q["proposition_id"])
    num_questions = len(questions)
    num_images = len(image_paths_by_sample) if image_paths_by_sample else len(replies) // max(num_questions, 1)
    if num_questions == 0 or len(replies) != num_images * num_questions:
        raise ValueError(f"expected {num_images} x {num_questions} replies, got {len(replies)}")

    row: dict[str, Any] = {
        "item_id": item_id,
        "num_images": num_images,
        "num_requests": len(replies),
        "evaluation": replies,
    }
    # compute_dpg_bench.py:213-215 drops an image if any question fails; an empty reply leaves this doc unscored.
    num_failed = sum(1 for reply in replies if not reply.strip())
    if num_failed:
        return {**row, "overall_score": None, "skipped": "judge_request_failed",
                "num_requests_failed": num_failed, "num_parse_failed": 0}

    raw_by_image: list[dict[int, float]] = []
    scores_by_image: list[dict[int, float]] = []
    parse_failed = 0
    for image_index in range(num_images):
        # compute_dpg_bench.py:135: float(answer == 'yes'); a reply that is neither yes nor no scores 0 (counted).
        raw: dict[int, float] = {}
        for i, q in enumerate(questions):
            verdict = _parse_yes(replies[image_index * num_questions + i])
            if verdict is None:
                parse_failed += 1
            raw[q["proposition_id"]] = 1.0 if verdict == 1.0 else 0.0
        # compute_dpg_bench.py:140-153: in proposition order, a question whose parent scores 0 scores 0; the dict is
        # updated in place, so a zeroed parent zeroes its children in turn.
        scores = dict(raw)
        for q in questions:
            for parent_id in _parse_dependencies(q["dependency"]):
                if scores.get(parent_id, 0.0) == 0.0:
                    scores[q["proposition_id"]] = 0.0
                    break
        raw_by_image.append(raw)
        scores_by_image.append(scores)

    # compute_dpg_bench.py:155-157: an image scores the mean of its zeroed questions, the prompt the mean of its images.
    image_scores = [_mean(list(scores.values())) for scores in scores_by_image]
    per_question = []
    for q in questions:
        pid = q["proposition_id"]
        l2 = _l2_category(q)
        per_question.append({
            "proposition_id": pid,
            "category_l1": l2.split("-")[0].strip(),  # compute_dpg_bench.py:232
            "category_l2": l2,
            "raw_scores": [raw[pid] for raw in raw_by_image],
            "scores": [scores[pid] for scores in scores_by_image],
        })
    return {
        **row,
        "overall_score": 100.0 * _mean(image_scores),
        "image_scores": [100.0 * score for score in image_scores],
        "per_question": per_question,
        "num_requests_failed": 0,
        "num_parse_failed": parse_failed,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r.get("overall_score") is not None]

    # compute_dpg_bench.py:208-233 pools category answers before dependency zero-out. Its cell loop overwrites
    # qid2scores_orig, retaining only the last grid cell per image (:130-138, :161).
    l1_scores: dict[str, list[float]] = defaultdict(list)
    l2_scores: dict[str, list[float]] = defaultdict(list)
    for r in scored:
        for q in r["per_question"]:
            l1_scores[q["category_l1"]].extend(q["raw_scores"])
            l2_scores[q["category_l2"]].extend(q["raw_scores"])

    return {
        # compute_dpg_bench.py:219,249: "DPG-Bench score", the mean over prompts of their image-averaged scores
        "overall_score": _mean([r["overall_score"] for r in scored]) if scored else None,
        "l1_category_scores": {
            cat: {"accuracy": 100.0 * _mean(scores), "num_questions": len(scores)}
            for cat, scores in sorted(l1_scores.items())
        },
        "l2_category_scores": {
            cat: {"accuracy": 100.0 * _mean(scores), "num_questions": len(scores)}
            for cat, scores in sorted(l2_scores.items())
        },
        "num_evaluated": len(results),
        "num_scored": len(scored),
        "num_skipped_judge_request_failed": sum(1 for r in results if r.get("skipped") == "judge_request_failed"),
        "num_images": sum(r["num_images"] for r in scored),
        "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
        "num_judge_requests_failed": sum(r.get("num_requests_failed", 0) for r in results),
        "num_judge_parse_failed": sum(r.get("num_parse_failed", 0) for r in results),
    }
