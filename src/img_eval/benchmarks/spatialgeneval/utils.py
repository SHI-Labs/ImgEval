# ruff: noqa: E501
"""SpatialGenEval scoring (github.com/AMAP-ML/SpatialGenEval @ 8b294b5,
scripts/spatialgeneval_stage1_eval.py and scripts/spatialgeneval_stage2_acc.py).

Stage 1 accepts five replies of exactly ten nonempty lines per image, retrying invalid replies within
a 25-attempt budget. Stage 2 requires four matching votes and averages per-question accuracy rounded
to 3 decimals. Judge settings are configurable; exhausted images have no score.
"""

from __future__ import annotations

import copy
import logging
from collections import Counter, defaultdict
from typing import Any

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = "You are a professional image critic."
# Stage 1 allows rollout * 5 attempts per image (stage1:146-150).
_ATTEMPTS_PER_ROLLOUT = 5
_QUESTIONS_PLACEHOLDER = "##Multiple-Choice Questions##"
# Keep the official leading newline and trailing space after "### Task Description: " (stage1:13-39).
_EVAL_PROMPT_TEMPLATE = "\n### Task Description: \n" + """You are tasked with carefully examining the provided image and answering the following 10 multiple-choice questions. You MUST ONLY rely on the provided image to answer the questions. DO NOT use any external resources like world knowledge or external information beyond the provided image.

### Multiple-Choice Questions:
##Multiple-Choice Questions##

### Instructions:
1. Answer these 10 questions on a separate 10 lines, beginning with the correct choice option (A/B/C/D/E/..., not the number) and followed by a detailed reason (in the same line as answer).
2. Maintain the exact order of the questions in your answers.
3. Provide only one answer per question.
4. Each answer must be on its own line.
5. Ensure the index of answers matches the index of questions.
6. Select the option 'E: None' when the image can not answer the question.

### Output Format (Example, 10 lines for 10 questions):
E: None - The image does not depict a log or any specific object categories clearly enough to match any listed options.
B: Large and brown bear, small and red fox - The bear is visibly larger and brown, while the fox is smaller and red.
C: The bear is on the left and the fox is on the right - The bear appears on the left and the fox on the right side of the image.
A: The bear is facing the fox - The bear is looking directly at the fox, indicating it is facing the fox.
B: They are positioned opposite each other on the left and right - They are facing each other from opposite sides of the image.
E: None - The image does not provide clear indication of height comparison that matches the provided statements.
B: They are positioned closely together - Bear and fox are seen near each other, interacting without any major distance or separation.
E: None - The image does not show any notable occlusion from logs or surrounding objects.
E: None - The image does not show the bear initiating any of the described motions.
E: None - No direct causal results of the bear's movement are depicted in the image.
"""


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _eval_prompt(questions: list[str]) -> str:
    """Official ``format_questions_prompt``: each question stripped, one per line."""
    return _EVAL_PROMPT_TEMPLATE.replace(_QUESTIONS_PLACEHOLDER, "\n".join(str(q).strip() for q in questions))


def _rollout_answers(reply: str, num_questions: int) -> list[str] | None:
    """Parse one rollout (stage1:159-162): one nonempty line per question, first character as answer.

    The answer is case-sensitive; discard an optional ``<think>`` block first.
    """
    text = reply.split("</think>")[-1] if "</think>" in reply else reply
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    if len(lines) != num_questions:
        return None
    return [line[0] for line in lines]


def _vote(answers: list[str], rollouts: list[list[str]], min_votes: int) -> tuple[list[bool], list[list[str]]]:
    """Official ``check_qa_model_preds`` (stage2:21-48): a question is correct when the right answer is among the
    options chosen by at least ``min_votes`` rollouts; also the options it reports (those, or the most frequent)."""
    correct: list[bool] = []
    selected: list[list[str]] = []
    for q_idx, answer in enumerate(answers):
        counts = Counter(preds[q_idx] for preds in rollouts if len(preds) > q_idx)
        if not counts:
            correct.append(False)
            selected.append([])
            continue
        high = [option for option, count in counts.items() if count >= min_votes]
        correct.append(bool(high) and answer in high)
        top = max(counts.values())
        selected.append(high or [option for option, count in counts.items() if count == top])
    return correct, selected


def _settings(args: dict[str, Any] | None) -> tuple[int, int]:
    args = args or {}
    num_rollouts = int(args.get("num_rollouts", 5))
    min_votes = int(args.get("min_votes", 4))
    if not 1 <= min_votes <= num_rollouts:
        raise ValueError(f"spatialgeneval needs 1 <= min_votes <= num_rollouts, got {min_votes} and {num_rollouts}")
    return num_rollouts, min_votes


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"prompt": str(doc["prompt"]).strip()}]


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """``num_rollouts`` copies of the official request (stage1:46-69): system prompt, then the questions and the
    image; the decoding comes from ``benchmark_args``."""
    args = benchmark_args or {}
    num_rollouts, _ = _settings(args)
    request: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _eval_prompt(doc["questions"])},
                    {"type": "image_path", "image_path": image_paths[0]},
                ],
            },
        ],
        "temperature": float(args.get("temperature", 0.6)),
        "max_tokens": int(args.get("max_tokens", 32768)),
    }
    return [copy.deepcopy(request) for _ in range(num_rollouts)]


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
    benchmark_args: dict[str, Any] | None = None,
    num_attempts: list[int] | None = None,
) -> dict[str, Any]:
    num_rollouts, min_votes = _settings(benchmark_args)
    replies = [str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in (results or [])]
    answers = list(doc["answers"])
    question_types = list(doc["question_type"])
    rollouts = [_rollout_answers(reply, len(answers)) for reply in replies]
    valid = [preds for preds in rollouts if preds is not None]
    invalid = [i for i, preds in enumerate(rollouts) if preds is None]
    # Count initial requests and retries toward the image's budget.
    attempts = sum(num_attempts) if num_attempts else len(replies)
    attempts_left = max(0, num_rollouts * _ATTEMPTS_PER_ROLLOUT - attempts)
    row: dict[str, Any] = {
        "scene": str(doc.get("scene", "")),
        "per_question_types": question_types,
        "ground_truth": answers,
        "rollout_answers": ["".join(preds) if preds is not None else None for preds in rollouts],
        "num_requests": len(replies),
        "num_attempts": attempts,
        "num_valid_replies": len(valid),
        # Keep valid replies; retry invalid replies individually while the image has attempts left.
        "num_parse_failed": attempts - len(valid),
        "retry_request_indices": invalid[:attempts_left],
        "evaluation": replies,
    }
    if len(valid) < num_rollouts:
        # Without enough valid replies once its attempts are used up, the official script leaves the image out.
        return {
            **row,
            "dropped": True,
            "per_question_scores": None,
            "selected_options": None,
            "avg_acc": None,
            "basic_acc": None,
            "spatial_acc": None,
            "overall_score": None,
        }

    correct, selected = _vote(answers, valid[:num_rollouts], min_votes)
    scores = [1.0 if ok else 0.0 for ok in correct]
    return {
        **row,
        "dropped": False,
        "per_question_scores": scores,
        "selected_options": selected,
        "avg_acc": 100.0 * _mean(scores),
        "basic_acc": 100.0 * _mean(scores[:2]),
        "spatial_acc": 100.0 * _mean(scores[2:]),
        "overall_score": 100.0 * _mean(scores),
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r.get("overall_score") is not None]
    num_dropped = sum(1 for r in results if r.get("dropped"))
    num_requests = sum(r.get("num_attempts", r.get("num_requests", 0)) for r in results)
    num_invalid = sum(r.get("num_parse_failed", 0) for r in results)
    if num_dropped:
        logger.warning(
            "spatialgeneval: %d/%d docs still had an invalid judge reply (not exactly one line per question) after "
            "the re-asks and are left out of the scores (summary: num_docs_dropped); %d/%d replies, re-asks "
            "included, were invalid.",
            num_dropped,
            len(results),
            num_invalid,
            num_requests,
        )

    # Official stage 2 (stage2:60-70): accuracy per question index over the docs, rounded to 3 decimals, averaged.
    all_preds = [r["per_question_scores"] for r in scored]
    columns = [round(sum(col) / len(all_preds), 3) for col in zip(*all_preds)] if all_preds else []
    overall = 100.0 * _mean(columns) if columns else None
    basic_acc = 100.0 * _mean(columns[:2]) if columns else None
    spatial_acc = 100.0 * _mean(columns[2:]) if columns else None

    # Column i is the i-th question type; every doc lists the types in the same order.
    type_orders = {tuple(r["per_question_types"]) for r in scored}
    names = list(type_orders.pop()) if len(type_orders) == 1 else [f"question_{i + 1}" for i in range(len(columns))]
    question_type_scores = {
        name: {"accuracy": 100.0 * column, "num_questions": len(all_preds)} for name, column in zip(names, columns)
    }

    # Per-scene accuracy (not in the official output): mean of the docs' accuracy.
    scene_scores: dict[str, list[float]] = defaultdict(list)
    for r in scored:
        scene_scores[r["scene"]].append(r["overall_score"])

    scene_summary = {
        scene: {"accuracy": _mean(scores), "num_prompts": len(scores)} for scene, scores in sorted(scene_scores.items())
    }
    return {
        "overall_score": overall,
        "basic_acc": basic_acc,
        "spatial_acc": spatial_acc,
        "num_evaluated": len(results),
        "num_scored": len(scored),
        "num_docs_dropped": num_dropped,
        "num_judge_requests": num_requests,
        "num_judge_parse_failed": num_invalid,
        "invalid_reply_rate": num_invalid / num_requests if num_requests else 0.0,
        "question_type_scores": question_type_scores,
        "scene_scores": scene_summary,
    }
