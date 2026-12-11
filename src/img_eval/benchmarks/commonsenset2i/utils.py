from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

# Official Commonsense-T2I scoring (github.com/zeyofu/Commonsense-T2I @ 07f2fdb, evaluate.py: eval_mllm/get_score).
# Each image is tested against both descriptions; (1, 1) uses a seeded tie-break. A prompt pair averages
# whether its image pairs support descriptions 1 and 2, respectively.


class _TieBreak:
    """Draw seeded tie-breaks for images that fit both descriptions (evaluate.py).

    Restart seed 42 for each evaluation and retry pass; visit prompt 1 images before prompt 2 images.
    """

    def __init__(self) -> None:
        self.restart()

    def restart(self) -> None:
        self._rng = random.Random(42)
        self._scored_docs: set[int] = set()

    def for_doc(self, doc: dict[str, Any]) -> random.Random:
        if id(doc) in self._scored_docs:
            self.restart()
        self._scored_docs.add(id(doc))
        return self._rng


_TIE_BREAK = _TieBreak()


def _binary_question(description: str) -> str:
    description_text = description.replace("\n", ", ")
    return (
        f'Can you tell me if the image generally fits the descriptions "{description_text}"? '
        "If it generally fits the descriptions, then return 1, otherwise, return 0. "
        "Give me number 1 or 0 only."
    )


def _build_binary_request(
    image_path: str, description: str, benchmark_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    args = benchmark_args or {}
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _binary_question(description)},
                    {"type": "image_path", "image_path": image_path},
                ],
            }
        ],
        "temperature": float(args.get("temperature", 0.6)),
        "max_tokens": int(args.get("max_tokens", 32768)),
    }


def _parse_binary_answer(raw_text: str) -> int:
    """A reply as evaluate.py reads it: ``int(reply.strip())``, -1 when that fails."""
    # Ignore optional thinking tokens before parsing the answer.
    text = raw_text.split("</think>")[-1]
    try:
        return int(text.strip())
    except ValueError:
        return -1


def _supporting_description(score1: int, score2: int, rng: random.Random) -> int:
    """evaluate.py tell_supporting_description: which description the image supports (0: neither)."""
    if score1 == 1 and score2 == 0:
        return 1
    if score1 == 0 and score2 == 1:
        return 2
    if score1 == 1 and score2 == 1:
        return rng.choice([1, 2])
    return 0


def _group_flat_results(results: list[Any], group_size: int) -> list[list[Any]]:
    return [results[i : i + group_size] for i in range(0, len(results), group_size)]


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"prompt": doc["prompt1"].strip()}, {"prompt": doc["prompt2"].strip()}]


def process_request(
    doc: dict[str, Any], image_paths: list[str], benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    # Restart tie-breaks when planning a new evaluation.
    _TIE_BREAK.restart()
    description1 = doc["description1"]
    description2 = doc["description2"]
    prompt1_image = image_paths[0]
    prompt2_image = image_paths[1]

    return [
        _build_binary_request(image_path=prompt1_image, description=description1, benchmark_args=benchmark_args),
        _build_binary_request(image_path=prompt1_image, description=description2, benchmark_args=benchmark_args),
        _build_binary_request(image_path=prompt2_image, description=description1, benchmark_args=benchmark_args),
        _build_binary_request(image_path=prompt2_image, description=description2, benchmark_args=benchmark_args),
    ]


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
) -> dict[str, Any]:
    raw_results = results or []
    # Four replies per sample: each image against both descriptions.
    answers = [[_parse_binary_answer(str(value)) for value in group] for group in _group_flat_results(raw_results, 4)]
    # The official draw order: prompt1's images 1..N, then prompt2's.
    rng = _TIE_BREAK.for_doc(doc)
    prompt1 = [_supporting_description(group[0], group[1], rng) for group in answers]
    prompt2 = [_supporting_description(group[2], group[3], rng) for group in answers]
    pairs = [1.0 if first == 1 and second == 2 else 0.0 for first, second in zip(prompt1, prompt2)]
    return {
        "category": doc["category"].strip(),
        "likelihood": int(doc["likelihood"]),
        "binary_scores": answers,
        "supports": {"prompt1": prompt1, "prompt2": prompt2},
        "overall_score": sum(pairs) / len(pairs) if pairs else None,
        "num_requests": len(raw_results),
        # Invalid binary replies support neither description (evaluate.py).
        "num_parse_failed": sum(1 for group in answers for answer in group if answer not in (0, 1)),
        "num_tie_breaks": sum(1 for group in answers for pair in (group[:2], group[2:]) if pair == [1, 1]),
        "evaluation": results,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r.get("overall_score") is not None]

    category_stats = defaultdict(lambda: {"num_scored": 0, "sum_score": 0.0})
    sum_score = 0.0

    for row in scored:
        score = row["overall_score"]
        sum_score += score
        category_stats[row["category"]]["num_scored"] += 1
        category_stats[row["category"]]["sum_score"] += score

    category_scores = {}
    for category, stats in sorted(category_stats.items()):
        n = stats["num_scored"]
        category_scores[category] = {
            "overall_score": stats["sum_score"] / n,
            "num_scored": n,
        }

    return {
        "overall_score": (sum_score / len(scored)) if scored else None,
        "num_evaluated": len(results),
        "num_scored": len(scored),
        "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
        "num_judge_parse_failed": sum(r.get("num_parse_failed", 0) for r in results),
        "num_tie_breaks": sum(r.get("num_tie_breaks", 0) for r in results),
        "category_scores": category_scores,
    }
