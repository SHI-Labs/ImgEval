# ruff: noqa: E501
"""WISE judging (github.com/PKU-YuanGroup/WISE @ 09b5539, WISE_legacy/gpt_eval.py and Calculate.py).

Uses official prompts, score parsing, retries, WiScore weights and category aggregation.
Judge settings are configurable.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

WISE_SYSTEM_PROMPT = "You are a professional Vincennes image quality audit expert, please evaluate the image quality strictly according to the protocol."

_EVAL_USER_TEMPLATE = """Please evaluate strictly and return ONLY the three scores as requested.

# Text-to-Image Quality Evaluation Protocol

## System Instruction
You are an AI quality auditor for text-to-image generation. Apply these rules with ABSOLUTE RUTHLESSNESS. Only images meeting the HIGHEST standards should receive top scores.

**Input Parameters**  \n- PROMPT: [User's original prompt to]  \n- EXPLANATION: [Further explanation of the original prompt] \n---

## Scoring Criteria

**Consistency (0-2):**  How accurately and completely the image reflects the PROMPT.
* **0 (Rejected):**  Fails to capture key elements of the prompt, or contradicts the prompt.
* **1 (Conditional):** Partially captures the prompt. Some elements are present, but not all, or not accurately.  Noticeable deviations from the prompt's intent.
* **2 (Exemplary):**  Perfectly and completely aligns with the PROMPT.  Every single element and nuance of the prompt is flawlessly represented in the image. The image is an ideal, unambiguous visual realization of the given prompt.

**Realism (0-2):**  How realistically the image is rendered.
* **0 (Rejected):**  Physically implausible and clearly artificial. Breaks fundamental laws of physics or visual realism.
* **1 (Conditional):** Contains minor inconsistencies or unrealistic elements.  While somewhat believable, noticeable flaws detract from realism.
* **2 (Exemplary):**  Achieves photorealistic quality, indistinguishable from a real photograph.  Flawless adherence to physical laws, accurate material representation, and coherent spatial relationships. No visual cues betraying AI generation.

**Aesthetic Quality (0-2):**  The overall artistic appeal and visual quality of the image.
* **0 (Rejected):**  Poor aesthetic composition, visually unappealing, and lacks artistic merit.
* **1 (Conditional):**  Demonstrates basic visual appeal, acceptable composition, and color harmony, but lacks distinction or artistic flair.
* **2 (Exemplary):**  Possesses exceptional aesthetic quality, comparable to a masterpiece.  Strikingly beautiful, with perfect composition, a harmonious color palette, and a captivating artistic style. Demonstrates a high degree of artistic vision and execution.

---

## Output Format

**Do not include any other text, explanations, or labels.** You must return only three lines of text, each containing a metric and the corresponding score, for example:

**Example Output:**
Consistency: 2
Realism: 1
Aesthetic Quality: 0

---

**IMPORTANT Enforcement:**

Be EXTREMELY strict in your evaluation. A score of '2' should be exceedingly rare and reserved only for images that truly excel and meet the highest possible standards in each metric. If there is any doubt, downgrade the score.

For **Consistency**, a score of '2' requires complete and flawless adherence to every aspect of the prompt, leaving no room for misinterpretation or omission.

For **Realism**, a score of '2' means the image is virtually indistinguishable from a real photograph in terms of detail, lighting, physics, and material properties.

For **Aesthetic Quality**, a score of '2' demands exceptional artistic merit, not just pleasant visuals.

--- \nHere are the Prompt and EXPLANATION for this evaluation:
PROMPT: "{prompt}"
EXPLANATION: "{explanation}"
Please strictly adhere to the scoring criteria and follow the template format when providing your results."""

_WISE_OFFICIAL_SCORE_PATTERN = re.compile(
    r"\*{0,2}(Consistency|Realism|Aesthetic Quality)\*{0,2}\s*[::]?\s*(\d)",
    flags=re.IGNORECASE,
)
_WISE_OFFICIAL_BARE_SCORE_LINE = re.compile(r"(?m)^\s*([0-2])\s*$")

_BUCKET_TO_COARSE = {
    "CULTURE": "culture",
    "TIME": "space-time",
    "SPACE": "space-time",
    "BIOLOGY": "science",
    "PHYSICS": "science",
    "CHEMISTRY": "science",
}
_CATEGORIES = tuple(dict.fromkeys(_BUCKET_TO_COARSE.values()))  # culture, space-time, science


def _extract_scores_official(raw_text: str) -> dict[str, float]:
    """Parse labelled scores as WISE_legacy/gpt_eval.py does; the last matching label wins.

    With no labels, accept three bare 0-2 scores in Consistency, Realism, Aesthetic order.
    """
    parsed = {}
    for key, value in _WISE_OFFICIAL_SCORE_PATTERN.findall(raw_text):
        parsed[key.lower().replace(" ", "_")] = float(value)
    if parsed:
        return parsed
    numbers = _WISE_OFFICIAL_BARE_SCORE_LINE.findall(raw_text)
    if len(numbers) >= 3:
        return {"consistency": float(numbers[0]), "realism": float(numbers[1]), "aesthetic_quality": float(numbers[2])}
    return parsed


# Official Calculate.py weights of the six categories in the overall WiScore.
_CATEGORY_WEIGHTS = {"CULTURE": 0.4, "TIME": 0.167, "SPACE": 0.133, "BIOLOGY": 0.1, "PHYSICS": 0.1, "CHEMISTRY": 0.1}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _selected(benchmark_args: dict[str, Any] | None, key: str, valid: Sequence[str]) -> set[str] | None:
    """The names ``benchmark_args[key]`` selects, or None when the argument is not set. It takes a list or a single
    name (``categories: culture`` means ``[culture]``); an empty list and a name not among ``valid`` are errors."""
    raw = (benchmark_args or {}).get(key)
    if raw is None:
        return None
    names = [str(item).strip() for item in (raw if isinstance(raw, list | tuple | set) else [raw])]
    unknown = [name for name in names if name not in valid]
    if not names or unknown:
        detail = f" (unknown: {unknown})" if unknown else " (leave the argument out to select all)"
        raise ValueError(f"wise benchmark_args.{key} must be one or more of {list(valid)}, got {raw!r}{detail}")
    return set(names)


def _parse_wise_scores(raw_text: str) -> tuple[float, float, float, bool]:
    # Ignore optional thinking tokens before parsing the answer.
    if "</think>" in raw_text:
        raw_text = raw_text.split("</think>")[-1].strip()
    scores = _extract_scores_official(raw_text)
    consistency = float(scores.get("consistency", 0.0))
    realism = float(scores.get("realism", 0.0))
    aesthetic_quality = float(scores.get("aesthetic_quality", 0.0))
    return consistency, realism, aesthetic_quality, len(scores) == 3


def _calculate_wiscore(consistency: float, realism: float, aesthetic_quality: float) -> float:
    return (0.7 * consistency + 0.2 * realism + 0.1 * aesthetic_quality) / 2.0


def doc_to_generation_plan(doc: dict[str, Any], benchmark_args: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    selected = _selected(benchmark_args, "categories", _CATEGORIES)
    if selected is not None and _BUCKET_TO_COARSE.get(str(doc["bucket"]).strip(), "") not in selected:
        return []
    return [{"prompt": doc["Prompt"].strip()}]


def process_request(doc: dict[str, Any], image_paths: list[str], benchmark_args: dict[str, Any] | None = None) -> dict[str, Any]:
    args = benchmark_args or {}
    # The dataset's own text, unstripped, as gpt_eval.py puts it into the protocol.
    eval_text = _EVAL_USER_TEMPLATE.format(prompt=doc["Prompt"], explanation=doc["Explanation"])
    return {
        "messages": [
            {
                "role": "system",
                "content": WISE_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": eval_text},
                    {"type": "image_path", "image_path": image_paths[0]},
                ],
            },
        ],
        "temperature": float(args.get("temperature", 0.6)),
        "max_tokens": int(args.get("max_tokens", 32768)),
    }


def process_results(doc: dict[str, Any], results: list[Any] | None = None) -> dict[str, Any]:
    parsed_samples = []
    unparsed: list[int] = []  # positions in results; gpt_eval.py asks again for each image on its own
    raw_results = results or []
    bucket = str(doc["bucket"]).strip()

    for position, item in enumerate(raw_results):
        consistency, realism, aesthetic_quality, all_found = _parse_wise_scores(str(item))
        if not all_found:
            # Official Calculate.py skips entire line if ANY metric is missing.
            unparsed.append(position)
            continue

        wiscore = _calculate_wiscore(consistency, realism, aesthetic_quality)
        parsed_samples.append((consistency, realism, aesthetic_quality, wiscore))

    if parsed_samples:
        consistency_mean = _mean([s[0] for s in parsed_samples])
        realism_mean = _mean([s[1] for s in parsed_samples])
        aesthetic_mean = _mean([s[2] for s in parsed_samples])
        wiscore_mean = _mean([s[3] for s in parsed_samples])
    else:
        consistency_mean = None
        realism_mean = None
        aesthetic_mean = None
        wiscore_mean = None

    return {
        "prompt_id": int(doc["prompt_id"]),
        "prompt": doc["Prompt"],
        "subcategory": doc["Subcategory"],
        "consistency": consistency_mean,
        "realism": realism_mean,
        "aesthetic_quality": aesthetic_mean,
        "overall_score": wiscore_mean,
        "bucket": bucket,
        "num_requests": len(raw_results),
        "num_parse_failed": len(unparsed),
        "retry_request_indices": unparsed,
        "evaluation": raw_results,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r.get("overall_score") is not None]

    category_scores = defaultdict(list)
    for row in scored:
        category_scores[row["bucket"]].append(row["overall_score"])

    # Calculate.py defines WiScore only when all six categories have scores; missing categories must not count as 0.
    summary: dict[str, Any] = {
        category: _mean(category_scores[category]) if category_scores[category] else None
        for category in _CATEGORY_WEIGHTS
    }
    summary.update(
        {
            "num_evaluated": len(results),
            "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
            "num_judge_parse_failed": sum(r.get("num_parse_failed", 0) for r in results),
        }
    )
    if all(summary[category] is not None for category in _CATEGORY_WEIGHTS):
        summary["overall_score"] = sum(weight * summary[category] for category, weight in _CATEGORY_WEIGHTS.items())
    else:
        summary["overall_score"] = None
    return summary
