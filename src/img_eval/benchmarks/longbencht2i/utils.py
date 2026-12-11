# ruff: noqa: E501
"""LongBench-T2I scoring (github.com/yczhou001/LongBench-T2I @ 332c11e, evaluate.py,
utils/evaluator.py, utils/prompt.py).

Uses official attribute prompts, score regex and rounded per-image, dimension and overall means;
the judge model and decoding remain configurable.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from typing import Any

CATEGORY_NAMES = [
    "Object",
    "Background and Environment",
    "Color and Tone",
    "Texture and Material",
    "Lighting and Shadow",
    "Text and Symbol",
    "Composition and Framing",
    "Pose and Expression",
    "Special Effects",
]

# utils/prompt.py (evaluator_category_prompt), byte for byte: it starts and ends with a newline and 8 of its lines end
# with two spaces (Markdown line breaks).
_EVAL_PROMPT_TEMPLATE = '''
### Instruction ###
You are a professional visual aesthetics evaluator.  
Your task is to assess how well an image represents a specific **Visual Attribute**, based on the provided **Attribute Description**, using the criteria below.

### Evaluation Criteria ###
Rate the visual representation using the following scale:

- **5 – Perfect Match**: The attribute is depicted exactly as described, with all key details visually realized.  
- **4 – Strong Match**: The attribute mostly matches with minor inconsistencies.  
- **3 – Partial Match**: The attribute is somewhat represented, but several important aspects are missing or incorrect.  
- **2 – Weak Match**: Very few elements match the description, and most are inaccurate.  
- **1 – No Match**: The attribute is not represented in the image at all.

### Input ###
- **Attribute Name**: {attribute_name}  
- **Attribute Description**:  
{attribute_description}

> Focus your evaluation only on this specific attribute. Ignore unrelated elements. Be clear and objective in your assessment.

### Output Format ###
Return exactly the following two fields:

**Evaluation Summary**: {{A brief explanation of what matches or does not match.}}  
**Score**: {{X}}
'''


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _parse_score(raw_text: str) -> int | None:
    """utils/evaluator.py:154-168: the first "**Score**: N", with one or two asterisks on each side (any 1-5 range
    check left out, as there); None for its -1."""
    text = raw_text
    if "</think>" in text:  # a reasoning judge's thoughts are not its answer
        text = text.split("</think>")[-1].strip()
    match = re.search(r"\*\*?Score\*\*?\s*:\s*[{(]*\s*(\d+)\s*[})]*", text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"prompt": str(doc["prompt"]).strip()}]


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """GemniEvaluator.evaluate (utils/evaluator.py:118-152): contents [image, prompt] in one user turn."""
    args = benchmark_args or {}
    temperature = float(args.get("temperature", 0.6))
    max_tokens = int(args.get("max_tokens", 32768))
    image_path = image_paths[0]

    categories = doc["categories"]
    requests = []
    for cat in categories:
        prompt_text = _EVAL_PROMPT_TEMPLATE.format(
            attribute_name=cat["name"],
            attribute_description=cat["description"],
        )
        requests.append({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_path", "image_path": image_path},
                        {"type": "text", "text": prompt_text},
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
    raw_results = [str(item) for item in (results or [])]
    categories = doc["categories"]

    per_category: list[dict[str, Any]] = []
    object_scores: list[int] = []
    judge_failures = 0
    unparsed = 0

    for i, cat in enumerate(categories):
        response = raw_results[i] if i < len(raw_results) else ""
        entry: dict[str, Any] = {"category": cat["name"], "score": None, "raw_response": response}
        if not response.strip():
            # No reply: the judge call failed (or replied with nothing through all its retries). evaluate.py:160-161
            # catches the failed call and leaves the attribute out of the image, denominator included.
            entry["judge_failed"] = True
            judge_failures += 1
            per_category.append(entry)
            continue
        score = _parse_score(response)
        entry["score"] = score
        per_category.append(entry)
        if score is None:
            unparsed += 1  # the official -1: it counts 0 in the image's average (evaluate.py:152-164)
        object_scores.append(-1 if score is None else score)

    # evaluate.py:163-165: the image's average divides the valid scores by every attribute it has a reply for.
    average = sum(s for s in object_scores if s != -1) / len(object_scores) if object_scores else None
    return {
        "category": "all",
        "per_category": per_category,
        "overall_score": average,
        "num_requests": len(categories),
        "num_parse_failed": judge_failures,
        "num_unparsed_scores": unparsed,
        "evaluation": raw_results,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    cat_scores: dict[str, list[int]] = defaultdict(list)

    scored = [r for r in results if r.get("overall_score") is not None]
    for r in scored:
        for entry in r["per_category"]:
            if entry["score"] is not None:
                cat_scores[entry["category"]].append(entry["score"])

    names = CATEGORY_NAMES + sorted(set(cat_scores) - set(CATEGORY_NAMES))
    # A category no image has a score for is null (num_scored 0), not 0.0.
    per_category_summary = {
        name: {
            "overall_score": _mean(cat_scores[name]) if cat_scores.get(name) else None,
            "num_scored": len(cat_scores.get(name, [])),
        }
        for name in names
    }

    # evaluate.py:164-215 rounds per-image, overall and per-attribute means to 2 decimals.
    image_averages = [round(r["overall_score"], 2) for r in scored]
    per_dimension_summary: dict[str, Any] = {}
    for name in names:
        values = cat_scores.get(name, [])
        if not values:
            continue
        per_dimension_summary[name] = {
            "samples_evaluated": len(values),
            "average_score": round(sum(values) / len(values), 2),
            "highest_score": max(values),
            "lowest_score": min(values),
            "variance": round(statistics.variance(values), 2) if len(values) > 1 else 0.0,
            "std_dev": round(statistics.stdev(values), 2) if len(values) > 1 else 0.0,
        }

    return {
        # Keep raw per-image means here; evaluate.py rounds them before calculating overall_average below.
        "overall_score": _mean([r["overall_score"] for r in scored]) if scored else None,
        "num_evaluated": len(results),
        "num_scored": len(scored),
        "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
        # Attributes left out because the judge call failed, and images left out because every call did.
        "num_judge_parse_failed": sum(r.get("num_parse_failed", 0) for r in results),
        "num_images_without_scores": len(results) - len(scored),
        "num_unparsed_scores": sum(r.get("num_unparsed_scores", 0) for r in results),
        "per_category": per_category_summary,
        "overall_average": round(sum(image_averages) / len(image_averages), 2) if image_averages else None,
        "highest_average": max(image_averages) if image_averages else None,
        "lowest_average": min(image_averages) if image_averages else None,
        "per_dimension_summary": per_dimension_summary,
    }
