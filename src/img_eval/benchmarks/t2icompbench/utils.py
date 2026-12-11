from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

# Official T2I-CompBench judging (github.com/Karine-Huang/T2I-CompBench @ 4aa4042,
# MLLM_eval/gpt4v_eval.py): category questions, score parsing and averages.
# Use the intended category branch and interpolated prompts; upstream's spatial condition (:154) is
# always true. Precomputed noun phrases follow upstream spaCy pins, without its string-replacement errors.
# The instruction around the scoring criteria is reworded; docs/benchmarks.md lists every difference.
_ATTRIBUTE_CATEGORIES = ("color", "shape", "texture")

_ATTRIBUTE_TEXT = (
    "You are my assistant to identify any objects and their {category} in the image. "
    "According to the image, evaluate if there is {chunk} in the image. "
    "Give a score according to the following criteria:\n"
    "4: there is {noun}, and {category} is {adj}.\n"
    "3: there is {noun}, {category} is mostly {adj}.\n"
    "2: there is {noun}, but it is not {adj}.\n"
    "1: no {noun} in the image.\n"
    "Provide your analysis and explanation in JSON format with the following keys: score (e.g., 1), "
    "explanation (within 20 words)."
)

_SPATIAL_TEXT = (
    "You are my assistant to identify objects and their spatial layout in the image. "
    'According to the image, evaluate if the text "{prompt}" is correctly portrayed in the image. '
    "Give a score according to the following criteria:\n"
    "5: correct spatial layout in the image for all objects mentioned in the text. "
    "4: basically, spatial layout of objects matches the text. "
    "3: spatial layout not aligned properly with the text. "
    "2: image not aligned properly with the text. "
    "1: image almost irrelevant to the text. "
    "Provide your analysis and explanation in JSON format with the following keys: score (e.g., 2), "
    "explanation (within 20 words)."
)

# One prompt per category of the dataset; gpt4v_eval.py calls non_spatial "action".
_TEXTS = {
    "spatial": _SPATIAL_TEXT,
    "3d_spatial": _SPATIAL_TEXT,
    "non_spatial": (
        "You are my assistant to identify the actions, events, objects and their relationships in the image. "
        'According to the image, evaluate if the text "{prompt}" is correctly portrayed in the image. '
        "Give a score according to the following criteria:\n"
        "5: the image accurately portrayed the actions, events and relationships between objects described in the "
        "text. "
        "4: the image portrayed most of the actions, events and relationships but with minor discrepancies. "
        "3: the image depicted some elements, but action relationships between objects are not correct. "
        "2: the image failed to convey the full scope of the text. "
        "1: the image did not depict any actions or events that match the text. "
        "Provide your analysis and explanation in JSON format with the following keys: score (e.g., 2), "
        "explanation (within 20 words)."
    ),
    "numeracy": (
        "You are my assistant to identify objects and their quantities in the image. "
        'According to the image, evaluate how well the image aligns with the text prompt: "{prompt}" '
        "Give a score according to the following criteria:\n"
        "5: correct numerical content in the image for all objects mentioned in the text "
        "4: basically, numerical content of objects matches the text "
        "3: numerical content not aligned properly with the text "
        "2: image not aligned properly with the text "
        "1: image almost irrelevant to the text "
        "Provide your analysis and explanation in JSON format with the following keys: score (e.g., 2), "
        "explanation (within 20 words)."
    ),
    "complex": (
        "You are my assistant to evaluate the correspondence of the image to a given text prompt. "
        "focus on the objects in the image and their attributes (such as color, shape, texture), spatial layout and "
        "action relationships. "
        'According to the image, evaluate how well the image aligns with the text prompt: "{prompt}" '
        "Give a score according to the following criteria:\n"
        "5: the image perfectly matches the content of the text prompt, with no discrepancies. "
        "4: the image portrayed most of the actions, events and relationships but with minor discrepancies. "
        "3: the image depicted some elements in the text prompt, but ignored some key parts or details. "
        "2: the image did not depict any actions or events that match the text. "
        "1: the image failed to convey the full scope in the text prompt. "
        "Provide your analysis and explanation in JSON format with the following keys: score (e.g., 2), "
        "explanation (within 20 words)."
    ),
}

# gpt4v_eval.py:258 requires a space after the colon and a comma after the score.
_SCORE_RE = re.compile(r'"score": (\d+),')


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _noun_phrases(doc: dict[str, Any]) -> list[list[str]]:
    """The (chunk, noun, adjectives) of each noun phrase of a color/shape/texture prompt (gpt4v_eval.py:119-135).

    shi-labs/T2I_CompBench holds them for all 900 such prompts, extracted with the spaCy versions the official
    evaluation pins (3.5.3, en_core_web_sm 3.5.0).
    """
    phrases = doc.get("noun_phrases")
    if not phrases:
        raise ValueError(
            f"T2I-CompBench asks one question per noun phrase of a {doc['category']} prompt, and this row has no "
            "noun_phrases; the benchmark's dataset carries them"
        )
    return [[str(p["chunk"]), str(p["noun"]), str(p["adj"])] for p in phrases]


def _parse_scores(response: str) -> list[int]:
    text = response.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    return [int(score) for score in _SCORE_RE.findall(text)]


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"prompt": str(doc["prompt"]).strip()}]


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One request per image, as gpt4v_eval.py:223-246 sends it: the image, then one text per question."""
    args = benchmark_args or {}
    category = str(doc["category"])
    prompt = str(doc["prompt"]).strip()
    if category in _ATTRIBUTE_CATEGORIES:
        texts = [
            _ATTRIBUTE_TEXT.format(category=category, chunk=chunk, noun=noun, adj=adj)
            for chunk, noun, adj in _noun_phrases(doc)
        ]
    elif category in _TEXTS:
        texts = [_TEXTS[category].format(prompt=prompt)]
    else:
        raise ValueError(f"unknown T2I-CompBench category {category!r}; expected one of "
                         f"{sorted([*_ATTRIBUTE_CATEGORIES, *_TEXTS])}")
    return {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image_path", "image_path": image_paths[0]}]
                + [{"type": "text", "text": text} for text in texts],
            },
        ],
        # img_eval's decoding (benchmark.yaml); gpt4v_eval.py:236-246 sends max_tokens 300 and no temperature (1.0).
        "temperature": float(args.get("temperature", 0.6)),
        "max_tokens": int(args.get("max_tokens", 32768)),
    }


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
) -> dict[str, Any]:
    replies = [str(item) for item in (results or [])]
    image_scores: list[float] = []
    parsed_scores: list[list[int]] = []
    unparsed = 0
    for reply in replies:
        scores = _parse_scores(reply)
        if not scores:
            unparsed += 1
        # gpt4v_eval.py:266-269: the mean of every score in the reply; a reply without one (or a failed request,
        # gpt4v_eval.py:284-287) scores 0, counted in num_parse_failed.
        image_scores.append(sum(scores) / len(scores) if scores else 0.0)
        parsed_scores.append(scores)

    return {
        "category": str(doc["category"]),
        "sub_split": str(doc.get("sub_split", "")),
        "image_scores": image_scores,
        "parsed_scores": parsed_scores,
        "overall_score": _mean(image_scores) if image_scores else None,
        "num_requests": len(replies),
        "num_parse_failed": unparsed,
        "evaluation": replies,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r.get("overall_score") is not None]

    # gpt4v_eval.py:306-308: one average per category, over its images.
    cat_scores: dict[str, list[float]] = defaultdict(list)
    sub_split_scores: dict[str, list[float]] = defaultdict(list)
    for r in scored:
        cat_scores[r["category"]].extend(r["image_scores"])
        if r["sub_split"]:
            sub_split_scores[r["sub_split"]].extend(r["image_scores"])

    category_results = {
        cat: {"overall_score": _mean(scores), "num_images": len(scores)} for cat, scores in sorted(cat_scores.items())
    }
    return {
        # The official script reports no number across categories: their unweighted mean.
        "overall_score": _mean([c["overall_score"] for c in category_results.values()]) if category_results else None,
        "category_scores": category_results,
        "sub_split_scores": {
            ss: {"overall_score": _mean(scores), "num_images": len(scores)}
            for ss, scores in sorted(sub_split_scores.items())
        },
        "num_evaluated": len(results),
        "num_scored": len(scored),
        "num_images": sum(len(r["image_scores"]) for r in scored),
        "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
        # replies without '"score": N,' (and failed requests), each scored 0 as gpt4v_eval.py does
        "num_judge_parse_failed": sum(r.get("num_parse_failed", 0) for r in results),
    }
