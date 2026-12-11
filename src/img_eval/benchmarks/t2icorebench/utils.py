# ruff: noqa: E501
"""T2I-CoReBench open-weight judging (github.com/KlingTeam/T2I-CoReBench @ ebf7b7a,
evaluate.py: start_evaluation_qwen).

Uses the official system template, case-sensitive yes/no parsing, empty-reply retries and per-dimension
means. Images are sent as stored rather than resized by qwen_vl_utils; the judge and decoding are configurable.
"""

from __future__ import annotations

import copy
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

TASKS = [
    "C-MI",
    "C-MA",
    "C-MR",
    "C-TR",
    "R-LR",
    "R-BR",
    "R-HR",
    "R-PR",
    "R-GR",
    "R-AR",
    "R-CR",
    "R-RR",
]

# evaluate.py:14-44 (TEMPLATE), byte for byte: the system message, starting and ending with a newline.
SYSTEM_PROMPT = """
You are an AI quality auditor for text-to-image generation.

Your task is to analyze the given image and answer a yes/no question based solely on its visual content. The question may relate to the presence of a specific object, its attributes, or relationships between multiple elements in the image.

You will also be given the original prompt used to generate the image. The prompt may provide additional context to help interpret the question, but it must never be used to supply or assume visual details.
Your judgment must rely entirely on the image itself. The image must contain clear, unmistakable visual evidence to justify a "yes" answer — the prompt cannot compensate for missing or ambiguous content.

Respond with:
- "yes" only if the answer is **clearly and unambiguously** yes based solely on the visual content. The visual evidence must be **strong, definitive, and require no assumptions or guesses**.
- "no" in **all other cases** — including if the relevant visual detail is missing, unclear, ambiguous, partially shown, obscured, or only suggested.

Even if the image closely matches what is described in the prompt, you must rely on **visible evidence** alone. If the relevant detail cannot be confirmed visually with certainty, answer "no".  
**Ambiguity equals no.**

For conditional questions, answer "yes" only if **both** the condition and the main clause are **clearly and unambiguously true** in the image. If **either part** is false or uncertain, respond "no".

Do **not** provide any explanation, justification, or extra text.  
Only return a single word: either "yes" or "no".

Example input:  
Prompt: "a golden retriever running in a grassy field under the sun"\nQuestion: "Is there a sun in the image?"  
Example output:  
"yes"

Example input:  
Prompt: "a white cat sitting on a red couch in a modern living room"  
Question: "Is the couch is present, is it red in color?"  
Example output:  
"no"
"""


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _selected(benchmark_args: dict[str, Any] | None, key: str, valid: Sequence[str]) -> set[str] | None:
    """The names ``benchmark_args[key]`` selects, or None when the argument is not set. It takes a list or a single
    name (``tasks: C-MI`` means ``[C-MI]``); an empty list and a name not among ``valid`` are errors."""
    raw = (benchmark_args or {}).get(key)
    if raw is None:
        return None
    names = [str(item).strip() for item in (raw if isinstance(raw, list | tuple | set) else [raw])]
    unknown = [name for name in names if name not in valid]
    if not names or unknown:
        detail = f" (unknown: {unknown})" if unknown else " (leave the argument out to select all)"
        raise ValueError(f"t2icorebench benchmark_args.{key} must be one or more of {list(valid)}, got {raw!r}{detail}")
    return set(names)


def _parse_yes_no(raw_text: str) -> int | None:
    """evaluate.py:229: 1 if a whole word "yes" occurs, else 0 if "no" does, else no score (case-sensitive)."""
    text = raw_text.strip()
    if "</think>" in text:  # a reasoning judge's answer follows its thoughts (evaluate.py:207-210)
        text = text.split("</think>")[-1].strip()
    if re.search(r"\byes\b", text):
        return 1
    if re.search(r"\bno\b", text):
        return 0
    return None


def _group_flat_results(results: list[Any], group_size: int) -> list[list[Any]]:
    return [results[i : i + group_size] for i in range(0, len(results), group_size)]


def doc_to_generation_plan(doc: dict[str, Any], benchmark_args: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    selected = _selected(benchmark_args, "tasks", TASKS)
    if selected is not None and str(doc["task"]).strip() not in selected:
        return []
    return [{"prompt": str(doc["Prompt"]).strip()}]


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One request per checklist question (evaluate.py:181-201): the system template, then the image and
    'Prompt: "..."\\nQuestion: "..."' with the dataset's text as it is."""
    prompt = str(doc["Prompt"])
    args = benchmark_args or {}
    temperature = float(args.get("temperature", 0.6))
    max_tokens = int(args.get("max_tokens", 32768))
    requests = []

    for question in (str(item["question"]) for item in doc["Checklist"]):
        requests.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_path", "image_path": image_paths[0]},
                        {
                            "type": "text",
                            "text": f'Prompt: "{prompt}"\nQuestion: "{question}"',
                        },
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
) -> dict[str, Any]:
    checklist = doc["Checklist"]
    task = str(doc["task"]).strip()
    raw_results = results or []

    sample_payloads = _group_flat_results(raw_results, len(checklist))

    scored_checklist = copy.deepcopy(checklist)
    score_by_question = defaultdict(list)
    image_scores: list[float | None] = []

    empty_replies: list[int] = []  # positions in results, asked again one by one as evaluate.py does
    invalid_answers = 0
    for sample_number, sample_payload in enumerate(sample_payloads):
        valid_sample_scores = []
        for checklist_idx, item in enumerate(sample_payload):
            reply = str(item)
            parsed = _parse_yes_no(reply)
            if parsed is None:
                # evaluate.py:82,207-229 retries empty replies; other answers without yes/no are omitted from the mean.
                if reply.split("</think>")[-1].strip():
                    invalid_answers += 1
                else:
                    empty_replies.append(sample_number * len(checklist) + checklist_idx)
                continue
            valid_sample_scores.append(parsed)
            score_by_question[checklist_idx].append(parsed)
        # evaluate.py:236-238: the image's score is the mean of its valid answers ("" without any).
        image_scores.append(_mean(valid_sample_scores) if valid_sample_scores else None)

    for checklist_idx, checklist_item in enumerate(scored_checklist):
        question_scores = score_by_question.get(checklist_idx, [])
        checklist_item["score"] = round(_mean(question_scores))

    scored_images = [score for score in image_scores if score is not None]
    return {
        "task": task,
        "prompt": str(doc["Prompt"]).strip(),
        "checklist": scored_checklist,
        "overall_score": _mean(scored_images) if scored_images else None,
        "image_scores": image_scores,
        "num_requests": sum(len(sp) for sp in sample_payloads),
        "num_parse_failed": len(empty_replies),
        "retry_request_indices": empty_replies,
        "num_invalid_answers": invalid_answers,
        "evaluation": sample_payloads,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    # evaluate.py:240-241 averages scored images within each dimension; invalid images are omitted.
    task_to_scores: dict[str, list[float]] = defaultdict(list)
    num_images = 0
    for row in results:
        image_scores = row["image_scores"]
        num_images += len(image_scores)
        task_to_scores[row["task"]].extend(score for score in image_scores if score is not None)

    summary: dict[str, Any] = {}
    for task, scores in sorted(task_to_scores.items()):
        if scores:
            summary[task] = _mean(scores)

    # T2I-CoReBench paper, Table 3: Composition and Reasoning "Mean" average their dimensions, Overall averages all 12.
    c_task_means = [summary[task] for task in TASKS if task.startswith("C-") and task in summary]
    r_task_means = [summary[task] for task in TASKS if task.startswith("R-") and task in summary]
    task_means = [summary[task] for task in sorted(summary)]
    summary["composition_mean_score"] = _mean(c_task_means) if c_task_means else None
    summary["reasoning_mean_score"] = _mean(r_task_means) if r_task_means else None
    summary["num_evaluated"] = len(results)
    summary["num_images"] = num_images
    summary["num_images_scored"] = sum(len(scores) for scores in task_to_scores.values())
    summary["num_judge_requests"] = sum(r.get("num_requests", 0) for r in results)
    # Replies still empty after the re-asks, and replies with neither "yes" nor "no": both get no score.
    summary["num_judge_parse_failed"] = sum(r.get("num_parse_failed", 0) for r in results)
    summary["num_invalid_answers"] = sum(r.get("num_invalid_answers", 0) for r in results)
    summary["overall_score"] = _mean(task_means) if task_means else None
    return summary
