"""Arena-T2I-Hard scoring (github.com/banyuanhao/Arena-T2I-Hard @ aa16a27, score_benchmark.py and
faithfulness/gemini_faithfulness.py; data lmarena-ai/Arena-T2I-Hard @ 1e5f734).

Scores in the official individual check mode (score_benchmark.py --check_mode individual): one judge call per selected
question with CHECK_SYSTEM_PROMPT, parse_check_answer, gating in BFS order over the dependency graph (a question with a
parent not answered yes is skipped and fails), summary_score per image, then the mean over a prompt's images and over
the prompts. The default oneshot mode asks one dependency level per call, built from the answers to the previous
level; img_eval sends all of a doc's requests in one round, so it cannot be reproduced. In individual mode an answer
depends only on the image, prompt and question: asking every selected question and gating afterwards gives the
official scores (the official run skips the calls whose answers the gating discards). The judge, its decoding and the
JPEG quality of the images it gets (official: 95) are img_eval's settings.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

QUESTION_TYPES = ("faithfulness", "aesthetics")

# gemini_faithfulness.py:104-118 (CHECK_SYSTEM_PROMPT), byte for byte: the backslashes join the lines they end.
CHECK_SYSTEM_PROMPT = """\
You are an impartial image quality judge. You will be given:
1. The original text-to-image prompt.
2. A specific yes/no verification question about the image.
3. The generated image.

Your task: look at the image and answer the question.

Rules:
- Answer with exactly one word: "yes", "no", or "irrelevant".
  - "yes"        = the image clearly satisfies the question.
  - "no"         = the image clearly does NOT satisfy the question.
  - "irrelevant" = the question does not apply to this image or cannot be \
determined from the image.
- Do NOT explain. Output ONLY one of the three words."""

# The answer codes of benchmark/README.md: yes, no, irrelevant, parse failure or API error, skipped (a parent not yes).
_ANSWER_NAMES = {1: "yes", 0: "no", -1: "irrelevant", -2: "parse_failed", -3: "skipped"}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _question_types(benchmark_args: dict[str, Any] | None) -> set[str] | None:
    """score_benchmark.py --question_types (:60-63, :163-166): the types scored, as a list or comma-separated; None for
    "all"."""
    raw = (benchmark_args or {}).get("question_types")
    if raw is None:
        return {"faithfulness"}
    tokens = [str(token).strip() for token in (raw if isinstance(raw, list | tuple | set) else str(raw).split(","))]
    if tokens == ["all"]:
        return None
    unknown = [token for token in tokens if token not in QUESTION_TYPES]
    if not tokens or unknown:
        detail = f" (unknown: {unknown})" if unknown else ""
        raise ValueError(
            f"arenat2ihard benchmark_args.question_types must be 'all' or one or more of {list(QUESTION_TYPES)}, "
            f"got {raw!r}{detail}"
        )
    return set(tokens)


def _selected_questions(doc: dict[str, Any], benchmark_args: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The doc's questions of the scored types (score_benchmark.py:60-63), in dataset order."""
    raw = doc["questions"]
    if isinstance(raw, dict):  # datasets can return the list of structs as columns (_normalize_record, :114-128)
        questions = [dict(zip(raw, values)) for values in zip(*raw.values())]
    else:
        questions = [dict(question) for question in raw]
    wanted = _question_types(benchmark_args)
    if wanted is None:
        return questions
    return [question for question in questions if question.get("type", "faithfulness") in wanted]


def _answer_text(reply: str) -> str:
    """The reply as parse_check_answer reads it, its <think> blocks removed (gemini_faithfulness.py:301-303, 346)."""
    text = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL)
    if "</think>" in text:  # the thoughts of a judge whose chat template opens <think> in the prompt
        text = text.split("</think>")[-1]
    return text.strip()


def _parse_check_answer(text: str) -> int:
    """parse_check_answer (gemini_faithfulness.py:341-351): 1, 0 or -1 for the first of "yes", "no", "irrelevant",
    in that order, found anywhere in the lower-cased reply ("Not sure" is a no); -2 for none of them."""
    cleaned = text.lower()
    for keyword, code in (("yes", 1), ("no", 0), ("irrelevant", -1)):
        if keyword in cleaned:
            return code
    return -2


def _bfs_levels(questions: list[dict[str, Any]]) -> list[list[int]]:
    """gemini_faithfulness.py:434-448, as there: question ids by dependency level, parents first."""
    q_by_id = {q["id"]: q for q in questions}
    remaining = set(q_by_id.keys())
    levels: list[list[int]] = []
    while remaining:
        level = [qid for qid in remaining if all(pid not in remaining for pid in q_by_id[qid]["depends_on"])]
        if not level:  # cycle guard
            level = list(remaining)
        levels.append(level)
        remaining -= set(level)
    return levels


def _gate_level(level: list[int], q_by_id: dict[int, dict[str, Any]], answers: dict[int, int]) -> list[int]:
    """gemini_faithfulness.py:489-498, as there: a question with a parent answered other than yes is skipped (-3); a
    parent that is not among the scored questions counts as yes. Returns the questions to ask."""
    to_call = []
    for qid in level:
        deps = q_by_id[qid]["depends_on"]
        if any(answers.get(pid, 1) <= 0 for pid in deps):
            answers[qid] = -3
        else:
            to_call.append(qid)
    return to_call


def _check(questions: list[dict[str, Any]], codes: dict[int, int]) -> list[int]:
    """check_batch in individual mode (gemini_faithfulness.py:521-549) given every question's parsed reply: level by
    level, the gated questions are skipped and the others take their reply's code. The answer codes, in order."""
    q_by_id = {q["id"]: q for q in questions}
    answers: dict[int, int] = {}
    for level in _bfs_levels(questions):
        for qid in _gate_level(level, q_by_id, answers):
            answers[qid] = codes[qid]
    return [answers.get(q["id"], -2) for q in questions]


def doc_to_generation_plan(doc: dict[str, Any], benchmark_args: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    _question_types(benchmark_args)  # a wrong name fails here, before any image, not when the judge is asked
    # score_benchmark.py scores the images generated for each of the 310 prompts.
    return [{"prompt": str(doc["prompt"]).strip()}]


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One request per selected question (check_batch, gemini_faithfulness.py:530-543; _check_one_qwen, :480-486): the
    system prompt, then the image and the prompt and question as they are."""
    args = benchmark_args or {}
    temperature = float(args.get("temperature", 0.6))
    max_tokens = int(args.get("max_tokens", 32768))
    prompt = str(doc["prompt"])
    return [
        {
            "messages": [
                {"role": "system", "content": CHECK_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_path", "image_path": image_paths[0]},
                        {"type": "text", "text": f"[Original Prompt]\n{prompt}\n\n[Question]\n{question['question']}"},
                    ],
                },
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        for question in _selected_questions(doc, args)
    ]


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
    benchmark_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    questions = _selected_questions(doc, benchmark_args)
    replies = [str(item) for item in (results or [])]
    num_questions = len(questions)
    replies_by_image = (
        [replies[i : i + num_questions] for i in range(0, len(replies), num_questions)] if questions else []
    )

    answers_by_image: list[list[int]] = []
    empty_replies: list[int] = []  # positions in results, asked again (judge_parse_retry_max_rounds)
    parse_failed = 0
    for image_index, image_replies in enumerate(replies_by_image):
        codes: dict[int, int] = {}
        for question_index, (question, reply) in enumerate(zip(questions, image_replies)):
            text = _answer_text(reply)
            if not text:
                # No answer: a failed request, a reply cut off at max_tokens, or thoughts alone. Still empty after the
                # re-asks, it is -2, as the official client's "" after 3 failed attempts (gemini_faithfulness.py:279).
                empty_replies.append(image_index * num_questions + question_index)
            codes[question["id"]] = _parse_check_answer(text)
            if codes[question["id"]] == -2:
                parse_failed += 1
        answers_by_image.append(_check(questions, codes))

    # summary_score (gemini_faithfulness.py:559-564): the share of the questions answered yes. A prompt scores the mean
    # over its images (score_benchmark.py:84-97); one without questions of the scored types is skipped (:75-78).
    image_scores = [sum(1 for code in answers if code == 1) / len(answers) for answers in answers_by_image]
    counts = Counter(_ANSWER_NAMES[code] for answers in answers_by_image for code in answers)
    return {
        "prompt_id": doc["prompt_id"],
        "question_ids": [question["id"] for question in questions],
        "answers": answers_by_image,
        "image_scores": image_scores,
        "overall_score": _mean(image_scores) if image_scores else None,
        "skipped": not image_scores,
        "answer_counts": {name: counts[name] for name in _ANSWER_NAMES.values()},
        "num_requests": len(replies),
        "num_parse_failed": parse_failed,
        "num_empty_replies": len(empty_replies),
        "retry_request_indices": empty_replies,
        "evaluation": replies,
    }


def aggregate_results(
    results: list[dict[str, Any]],
    benchmark_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # aggregate (score_benchmark.py:104-111): the mean over the prompts scored (0.0 there when there is none).
    scored = [row["overall_score"] for row in results if row["overall_score"] is not None]
    counts: Counter[str] = Counter()
    for row in results:
        counts.update(row["answer_counts"])
    wanted = _question_types(benchmark_args)
    return {
        "overall_score": _mean(scored) if scored else None,
        "num_evaluated": len(results),
        "num_scored": len(scored),
        "num_skipped": len(results) - len(scored),
        "num_images": sum(len(row["image_scores"]) for row in results),
        "num_judge_requests": sum(row["num_requests"] for row in results),
        # Replies with none of "yes", "no", "irrelevant", gated questions' included; the empty ones were asked again.
        "num_judge_parse_failed": sum(row["num_parse_failed"] for row in results),
        "num_empty_replies": sum(row["num_empty_replies"] for row in results),
        # The official answers to every image's questions after the gating, by code: 1, 0, -1, -2 and -3.
        "answer_counts": {name: counts[name] for name in _ANSWER_NAMES.values()},
        "question_types": "all" if wanted is None else sorted(wanted),
    }
