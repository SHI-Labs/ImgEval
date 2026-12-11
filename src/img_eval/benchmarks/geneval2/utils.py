"""GenEval2 Soft-TIFA scoring (github.com/facebookresearch/GenEval2 @ a6e82d2, evaluation.py).

The official judge scores one greedy first token per VQA atom. Accepted answer probabilities form each
atom's soft score; the prompt geometric mean is the headline, with arithmetic mean also reported.

OpenAI top-20 logprobs omit lower-ranked answers. Missing probabilities count as zero (floored for
the geometric mean), so results can differ from full-softmax evaluation.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any

logger = logging.getLogger(__name__)

_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}

_VQA_SUFFIX = " Answer in one word."
# What a reply that answers starts with: yes or no, or a count.
_ANSWER_STARTS = {"yes", "no", "none", "zero", *_NUMBER_WORDS, *(str(number) for number in range(100))}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _gmean(values: list[float]) -> float:
    """Geometric mean; floor missing top-20 answer probabilities at 1e-12 (the full softmax is positive)."""
    if not values:
        return 0.0
    product = 1.0
    for v in values:
        product *= max(v, 1e-12)
    return product ** (1.0 / len(values))


def _answer_tokens(question: str, expected: str) -> list[str]:
    """The official answer list (evaluation.py:136-141)."""
    if question.startswith("How many"):
        answer = expected.strip().lower()
        cap = answer.capitalize()
        numeric = _NUMBER_WORDS.get(answer, "other")
        return [answer, cap, " " + answer, " " + cap, numeric, " " + numeric]
    return ["Yes", "yes", " yes", " Yes"]


def _soft_score_from_logprobs(logprobs_data: list[dict[str, Any]], answer_tokens: list[str]) -> float:
    """Sum the probabilities of the accepted answer tokens among the first generated token's top log-probabilities."""
    top_logprobs = logprobs_data[0].get("top_logprobs", []) if logprobs_data else []
    token_to_logprob: dict[str, float] = {entry["token"]: entry["logprob"] for entry in top_logprobs}
    return sum(math.exp(token_to_logprob[token]) for token in answer_tokens if token in token_to_logprob)


def _answers_first(logprobs_data: list[dict[str, Any]]) -> bool:
    """Check that the first token is an answer; Soft-TIFA does not score a later answer after reasoning."""
    token = str(logprobs_data[0].get("token", "")) if logprobs_data else ""
    return token.strip().strip(".,!").lower() in _ANSWER_STARTS


def _question_score(item: Any, question: str, expected: str) -> tuple[str, float | None]:
    """("ok", soft score), or why the question has none: "no_reply" (the judge request failed or the reply is empty)
    or "no_logprobs" (a reply without the top log-probabilities the score is computed from)."""
    if isinstance(item, dict) and item.get("logprobs"):
        if item["logprobs"][0].get("top_logprobs"):
            return "ok", _soft_score_from_logprobs(item["logprobs"], _answer_tokens(question, expected))
        return "no_logprobs", None
    text = item.get("text", "") if isinstance(item, dict) else ("" if item is None else str(item))
    return ("no_logprobs", None) if text.strip() else ("no_reply", None)


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"prompt": str(doc["prompt"]).strip()}]


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One judge request per VQA question, with logprobs for Soft-TIFA scoring."""
    args = benchmark_args or {}
    temperature = float(args.get("temperature", 0.0))
    max_tokens = int(args.get("max_tokens", 1))
    top_logprobs = int(args.get("top_logprobs", 20))
    image_path = image_paths[0]

    requests = []
    for question, _answer in doc["vqa_list"]:
        requests.append({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_path", "image_path": image_path},
                        {"type": "text", "text": str(question) + _VQA_SUFFIX},
                    ],
                },
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": top_logprobs,
        })
    return requests


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
) -> dict[str, Any]:
    raw_results = results or []
    vqa_list = doc["vqa_list"]
    skills = doc["skills"]

    per_question_scores: list[float | None] = []
    per_question_status: list[str] = []
    not_answered_first = 0
    for i, (question, expected) in enumerate(vqa_list):
        item = raw_results[i] if i < len(raw_results) else None
        status, score = _question_score(item, question, expected)
        per_question_status.append(status)
        per_question_scores.append(score)
        not_answered_first += status == "ok" and not _answers_first(item["logprobs"])

    # Exclude and count questions without a score; the official script stops at the first failure.
    valid_scores = [s for s in per_question_scores if s is not None]
    am_score = _mean(valid_scores) if valid_scores else None
    gm_score = _gmean(valid_scores) if valid_scores else None

    evaluation = []
    for item in raw_results:
        if isinstance(item, dict):
            evaluation.append(item.get("text", ""))
        else:
            evaluation.append(str(item))

    return {
        "atom_count": int(doc["atom_count"]),
        "per_question_scores": per_question_scores,
        "per_question_skills": list(skills),
        "per_question_status": per_question_status,
        "tifa_am": am_score,
        "tifa_gm": gm_score,
        "overall_score": 100.0 * gm_score if gm_score is not None else None,
        "num_requests": len(raw_results),
        "num_parse_failed": len(per_question_scores) - len(valid_scores),
        "num_questions_failed_request": per_question_status.count("no_reply"),
        "num_questions_without_logprobs": per_question_status.count("no_logprobs"),
        "num_questions_not_answered_first": not_answered_first,
        "evaluation": evaluation,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r.get("overall_score") is not None]
    num_asked = sum(len(r["per_question_scores"]) for r in results)
    num_failed = sum(r.get("num_questions_failed_request", 0) for r in results)
    num_without_logprobs = sum(r.get("num_questions_without_logprobs", 0) for r in results)
    num_questions_scored = num_asked - num_failed - num_without_logprobs
    num_not_answered_first = sum(r.get("num_questions_not_answered_first", 0) for r in results)
    if num_asked and not num_questions_scored:
        raise RuntimeError(
            f"geneval2: none of the {num_asked} judge replies can be scored ({num_without_logprobs} without "
            f"logprobs, {num_failed} failed requests). Soft-TIFA scores the top_logprobs of the reply's first token; "
            "use a judge endpoint that returns them (vLLM does)."
        )
    if num_failed or num_without_logprobs:
        logger.warning(
            "geneval2: %d/%d questions have no score and are left out of their prompt's means: %d judge requests "
            "failed, %d replies came without logprobs (summary: num_questions_failed_request, "
            "num_questions_without_logprobs)",
            num_failed + num_without_logprobs,
            num_asked,
            num_failed,
            num_without_logprobs,
        )

    if num_questions_scored and num_not_answered_first * 2 >= num_questions_scored:
        raise RuntimeError(
            f"geneval2: {num_not_answered_first} of the {num_questions_scored} judge replies do not start with an "
            "answer (yes, no or a count). Soft-TIFA scores the reply's first token, so a reply that starts with "
            "anything else scores about 0 whatever the image shows, and the scores of this run would mean nothing. "
            "Use a judge that answers first: turn its thinking off (for a Qwen3 judge, extra_body: "
            "{chat_template_kwargs: {enable_thinking: false}} in the judge config), or use a judge that does not "
            "think."
        )

    # Per-skill (Soft-TIFA AM over the atoms, as soft_tifa_analysis.py), skip questions without a score.
    skill_correct: dict[str, float] = defaultdict(float)
    skill_total: dict[str, int] = defaultdict(int)
    for r in scored:
        for score, skill in zip(r["per_question_scores"], r["per_question_skills"]):
            if score is None:
                continue
            skill_correct[skill] += score
            skill_total[skill] += 1

    skill_scores = {
        skill: {
            "accuracy": 100.0 * skill_correct[skill] / skill_total[skill],
            "num_questions": skill_total[skill],
        }
        for skill in sorted(skill_total)
    }

    # Per-atomicity (Soft-TIFA GM, as soft_tifa_analysis.py).
    atomicity_gm_scores: dict[int, list[float]] = defaultdict(list)
    for r in scored:
        atomicity_gm_scores[r["atom_count"]].append(r["tifa_gm"])

    atomicity_scores = {
        str(ac): {
            "accuracy": 100.0 * _mean(gm_list),
            "num_prompts": len(gm_list),
        }
        for ac, gm_list in sorted(atomicity_gm_scores.items())
    }

    # Overall (evaluation.py:186-191): each prompt's GM or AM, averaged over the prompts.
    return {
        "overall_score": 100.0 * _mean([r["tifa_gm"] for r in scored]) if scored else None,
        "overall_score_am": 100.0 * _mean([r["tifa_am"] for r in scored]) if scored else None,
        "num_evaluated": len(results),
        "num_scored": len(scored),
        "num_docs_dropped": len(results) - len(scored),
        "num_docs_partially_scored": sum(1 for r in scored if r.get("num_parse_failed", 0)),
        "num_questions_asked": num_asked,
        "num_questions_scored": num_questions_scored,
        "num_questions_failed_request": num_failed,
        "num_questions_without_logprobs": num_without_logprobs,
        "num_questions_not_answered_first": num_not_answered_first,
        "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
        "num_judge_parse_failed": sum(r.get("num_parse_failed", 0) for r in results),
        "skill_scores": skill_scores,
        "atomicity_scores": atomicity_scores,
    }
