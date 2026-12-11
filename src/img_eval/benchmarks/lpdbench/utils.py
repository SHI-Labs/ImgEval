"""LPD-Bench scoring (github.com/basiclab/PromptMoG @ 80e7c78, eval_utils/eval_lpd.py and gen_utils/dataset.py; data
shi-labs/LPD-Bench, a copy of data/lpd_bench).

Generation uses the prompt stripped and lower-cased (gen_utils/dataset.py:29). Each question of the semantic, spatial
and stylistic categories goes to the judge with the image as `question + " Please answer in Yes/No."`
(submit_to_vqa_model, eval_lpd.py:93-132); it scores the probability of the token "Yes" as the first reply token, a
category the mean over its questions (:236-253), and each category the mean over the prompts (:261-276).

The official VQA model is Qwen3-VL-30B-A3B-Instruct with the full softmax; here the judge's top-k logprobs give the
probability (a "Yes" outside them counts as 0). The official script also reports an aesthetic score (Aesthetic
Predictor V2.5), a separate model that is not computed here. `overall_score` (not official) is the mean of the three
category scores.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any

logger = logging.getLogger(__name__)

CATEGORIES = ("semantic", "spatial", "stylistic")
_SUFFIX = " Please answer in Yes/No."
_YES = "Yes"  # eval_lpd.py:172: answer_token_idx = vqa_processor.tokenizer.encode("Yes")[0]
_ANSWER_STARTS = {"yes", "no"}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _questions(doc: dict[str, Any]) -> list[tuple[str, str]]:
    """(category, question) in the official order: semantic, spatial, stylistic, each in dataset order."""
    return [(category, str(question)) for category in CATEGORIES for question in doc[f"{category}_questions"]]


def _yes_probability(item: Any) -> tuple[str, float | None, bool]:
    """(status, P("Yes") of the first reply token, whether that token is yes or no). Status "ok", "no_logprobs" (a reply
    without top logprobs) or "no_reply" (a failed request or an empty reply)."""
    if isinstance(item, dict) and item.get("logprobs"):
        first = item["logprobs"][0]
        top = first.get("top_logprobs") or []
        if not top:
            return "no_logprobs", None, False
        logprob = {str(entry["token"]): float(entry["logprob"]) for entry in top}
        answered = str(first.get("token", "")).strip().lower() in _ANSWER_STARTS
        return "ok", math.exp(logprob[_YES]) if _YES in logprob else 0.0, answered
    text = item.get("text", "") if isinstance(item, dict) else ("" if item is None else str(item))
    return ("no_logprobs" if text.strip() else "no_reply"), None, False


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    # gen_utils/dataset.py:29: the official images are generated from the stripped, lower-cased prompt.
    return [{"prompt": str(doc["prompt"]).strip().lower()}]


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One request per question (submit_to_vqa_model, eval_lpd.py:93-132): the image, then the question and suffix."""
    args = benchmark_args or {}
    temperature = float(args.get("temperature", 0.0))
    max_tokens = int(args.get("max_tokens", 1))
    top_logprobs = int(args.get("top_logprobs", 20))
    return [
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_path", "image_path": image_paths[0]},
                        {"type": "text", "text": question + _SUFFIX},
                    ],
                },
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": top_logprobs,
        }
        for _category, question in _questions(doc)
    ]


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
) -> dict[str, Any]:
    questions = _questions(doc)
    raw = results or []
    scores: list[float | None] = []
    statuses: list[str] = []
    not_answered_first = 0
    for i in range(len(questions)):
        status, score, answered = _yes_probability(raw[i] if i < len(raw) else None)
        statuses.append(status)
        scores.append(score)
        not_answered_first += status == "ok" and not answered
    by_category: dict[str, list[float]] = {category: [] for category in CATEGORIES}
    for (category, _question), score in zip(questions, scores):
        if score is not None:
            by_category[category].append(score)
    # A category scores the mean over its questions (eval_lpd.py:253); questions without a score are left out.
    category_scores = {c: (_mean(v) if v else None) for c, v in by_category.items()}
    valid = [s for s in category_scores.values() if s is not None]
    return {
        "prompt_id": int(doc["prompt_id"]),
        "theme": str(doc["theme"]),
        **{f"{c}_score": category_scores[c] for c in CATEGORIES},
        "overall_score": _mean(valid) if len(valid) == len(CATEGORIES) else None,
        "per_question_categories": [c for c, _q in questions],
        "per_question_scores": scores,
        "per_question_status": statuses,
        "num_requests": len(raw),
        # Questions without a score: a failed request, or a reply without the logprobs it is scored from.
        "num_parse_failed": len(statuses) - statuses.count("ok"),
        "num_questions_failed_request": statuses.count("no_reply"),
        "num_questions_without_logprobs": statuses.count("no_logprobs"),
        "num_questions_not_answered_first": not_answered_first,
        "evaluation": [item.get("text", "") if isinstance(item, dict) else str(item) for item in raw],
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    num_asked = sum(len(r["per_question_scores"]) for r in results)
    num_failed = sum(r["num_questions_failed_request"] for r in results)
    num_without_logprobs = sum(r["num_questions_without_logprobs"] for r in results)
    num_scored = num_asked - num_failed - num_without_logprobs
    num_not_answered_first = sum(r["num_questions_not_answered_first"] for r in results)
    if num_asked and not num_scored:
        raise RuntimeError(
            f"lpdbench: none of the {num_asked} judge replies can be scored ({num_without_logprobs} without logprobs, "
            f"{num_failed} failed requests). LPD-Bench scores the top_logprobs of the reply's first token; use a judge "
            "endpoint that returns them (vLLM does)."
        )
    if num_failed or num_without_logprobs:
        logger.warning(
            "lpdbench: %d/%d questions have no score and are left out of their category means (%d failed requests, "
            "%d replies without logprobs)",
            num_failed + num_without_logprobs,
            num_asked,
            num_failed,
            num_without_logprobs,
        )
    if num_scored and num_not_answered_first * 2 >= num_scored:
        raise RuntimeError(
            f"lpdbench: {num_not_answered_first} of the {num_scored} judge replies do not start with yes or no. "
            "LPD-Bench scores the probability of 'Yes' as the reply's first token, so a reply that starts with "
            "anything else scores about 0 whatever the image shows, and the scores of this run would mean nothing. "
            "Use a judge that answers first: turn its thinking off (for a Qwen3 judge, extra_body: "
            "{chat_template_kwargs: {enable_thinking: false}} in the judge config), or use a judge that does not "
            "think."
        )

    # eval_lpd.py:261-276: each category's mean over the prompts (here over the prompts with a score in it).
    category_scores = {}
    for c in CATEGORIES:
        values = [r[f"{c}_score"] for r in results if r[f"{c}_score"] is not None]
        category_scores[c] = _mean(values) if values else None
    complete = [v for v in category_scores.values() if v is not None]

    by_theme: dict[str, list[float]] = defaultdict(list)
    for r in results:
        if r["overall_score"] is not None:
            by_theme[r["theme"]].append(r["overall_score"])

    return {
        **{f"{c}_score": category_scores[c] for c in CATEGORIES},
        "overall_score": _mean(complete) if len(complete) == len(CATEGORIES) else None,
        "theme_scores": {theme: _mean(values) for theme, values in sorted(by_theme.items())},
        "num_evaluated": len(results),
        "num_questions": num_asked,
        "num_questions_scored": num_scored,
        "num_questions_failed_request": num_failed,
        "num_questions_without_logprobs": num_without_logprobs,
        "num_questions_not_answered_first": num_not_answered_first,
        "num_judge_requests": sum(r["num_requests"] for r in results),
        "num_judge_parse_failed": sum(r["num_parse_failed"] for r in results),
    }
