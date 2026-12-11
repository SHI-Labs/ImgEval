from __future__ import annotations

import logging
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from img_eval.runtime_types import PreviousTurnOutput

logger = logging.getLogger(__name__)

# Official ImgEdit-Bench scoring (github.com/PKU-YuanGroup/ImgEdit @ b798481, Benchmark/):
# - basic: Basic/basic_bench.py asks, step1_get_avgscore.py scores a reply, step2_typescore.py averages per edit type;
# - UGE: UGE/UGE_bench.py asks, get_average_score.py scores a reply and averages;
# - multi-turn: no script. Multiturn/Multiturn_readme.md: the edits are judged by hand. Its documents are generated
#   here turn by turn and not judged.
# The judge model and its decoding are img_eval's (benchmark_args).

_SUITES = ("basic", "uge", "multiturn")
# The dataset's subsets: the edit types of the basic suite, the UGE set, and the kinds of multi-turn documents.
_SUBSETS = (
    "add", "adjust", "extract", "replace", "remove", "background", "style", "compose", "action",
    "uge",
    "content_memory", "content_understand", "version_backtrace",
)
# step1_get_avgscore.py:12, step2_typescore.py:15-17, get_average_score.py:12,24: every official number has 2 decimals.
_DECIMALS = 2
# The response format of the UGE prompt (UGE_bench.py:29-30) ends at its "Brief reasoning" line, while
# get_average_score.py:8-10 reads the score from a line "<label>: <number>": a judge that follows the format gives
# no score. This line completes the format in the words of the basic prompts (prompts.json).
_UGE_SCORE_LINE = "Score: A number from 1 to 5.\n"
# What may follow the number of a score line that the official scripts do not read: a remark in parentheses without a
# digit ("4 (Good)"), a closing period ("4."), or both ("4 (Good)."). Upstream's own sample replies carry them
# (UGE_bench_readme.md:130-131: "Score: 2.", "Score: 3 (Acceptable)"). Anything else after the number stays unread:
# a second number, a fraction ("4/5"), a range ("4-5"), a decimal ("4.5"), words outside parentheses.
_SCORE_WITH_REMARK = re.compile(r"([0-9]+)[ \t]*(?:\([^()0-9]+\))?[ \t]*\.?")


def _selected(benchmark_args: dict[str, Any] | None, key: str, valid: Sequence[str]) -> set[str] | None:
    """The names ``benchmark_args[key]`` selects, or None when the argument is not set. It takes a list or a single
    name (``suites: uge`` means ``[uge]``); an empty list and a name not among ``valid`` are errors."""
    raw = (benchmark_args or {}).get(key)
    if raw is None:
        return None
    names = [str(item).strip() for item in (raw if isinstance(raw, list | tuple | set) else [raw])]
    unknown = [name for name in names if name not in valid]
    if not names or unknown:
        detail = f" (unknown: {unknown})" if unknown else " (leave the argument out to select all)"
        raise ValueError(f"imgedit benchmark_args.{key} must be one or more of {list(valid)}, got {raw!r}{detail}")
    return set(names)


def _scores(text: str) -> list[int]:
    """The integer scores of a reply: its lines of the form "<label>: <digits>", as step1_get_avgscore.py:4-13 and
    get_average_score.py:4-13 read them.

    A reply without such a line is read once more for score lines whose number is followed by a remark in
    parentheses or a closing period (``_SCORE_WITH_REMARK``): the official scripts find no score in "Score: 4 (Good)".
    Only then: a reply the official scripts score keeps their value, whatever its other lines say. The line is the
    official one in both readings: a label, one ": ", the value. Fractions, ranges, decimals and a line with several
    scores give no score in either.
    """
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    values = [parts[1] for line in text.splitlines() if len(parts := line.strip().split(": ")) == 2]
    scores = []
    for value in values:
        if value.isdigit():
            try:
                scores.append(int(value))
            except ValueError:  # str.isdigit() also takes digits int() refuses ("²"): the official script crashes
                continue
    if scores:
        return scores
    return [int(match.group(1)) for value in values if (match := _SCORE_WITH_REMARK.fullmatch(value))]


def _selected_for_generation(doc: dict[str, Any], benchmark_args: dict[str, Any] | None) -> bool:
    suites = _selected(benchmark_args, "suites", _SUITES)
    subsets = _selected(benchmark_args, "subsets", _SUBSETS)
    if suites is not None and str(doc["suite"]).strip() not in suites:
        return False
    return subsets is None or str(doc["subset"]).strip() in subsets


def doc_to_generation_plan(
    doc: dict[str, Any],
    benchmark_args: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One edit of the source image; a multi-turn document's later turns each edit the previous turn's output."""
    if not _selected_for_generation(doc, benchmark_args):
        return []

    turn_prompts = [str(item).strip() for item in doc["turn_prompts"]]
    plan: list[dict[str, Any]] = [{"prompt": turn_prompts[0], "images": [doc["source_image"]]}]
    plan += [{"prompt": prompt, "images": [PreviousTurnOutput()]} for prompt in turn_prompts[1:]]
    return plan


def doc_is_judged(doc: dict[str, Any]) -> bool:
    """A multi-turn document is generated turn by turn and not judged: Multiturn_readme.md has its edits judged by
    hand, and there is no script for them."""
    return str(doc["suite"]).strip() != "multiturn"


def process_request(
    doc: dict[str, Any], image_paths: list[str], benchmark_args: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """basic_bench.py:23-50 and UGE_bench.py:42-70: the prompt, the original image, the edited image.

    A multi-turn document has no request: it is not judged.
    """
    if not doc_is_judged(doc):
        return None
    suite = str(doc["suite"]).strip()

    args = benchmark_args or {}
    # The template (prompts.json[edit_type], or UGE_bench.py's prompt) and the instruction as the dataset has them:
    # neither is stripped (basic_bench.py:36-37, UGE_bench.py:55).
    rendered_prompt = str(doc["judge_prompt_template"]).replace("<edit_prompt>", str(doc["turn_prompts"][0]))
    if suite == "uge":
        rendered_prompt += _UGE_SCORE_LINE
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": rendered_prompt},
                    {"type": "image", "image": doc["source_image"]},
                    {"type": "image_path", "image_path": image_paths[0]},
                ],
            }
        ],
        "temperature": float(args.get("temperature", 0.6)),
        "max_tokens": int(args.get("max_tokens", 32768)),
    }


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
) -> dict[str, Any]:
    """Average the reply's scores, rounded to 2 decimals (step1_get_avgscore.py:4-13, get_average_score.py:4-13).

    A reply without a score (``_scores``) leaves the item unscored, as both official scripts leave it out.
    """
    raw_results = results or []

    suite = str(doc["suite"]).strip()
    subset = str(doc["subset"]).strip()
    turn_prompts = [str(item).strip() for item in doc["turn_prompts"]]
    if not doc_is_judged(doc):
        return {
            "suite": suite,
            "subset": subset,
            "turn_prompts": turn_prompts,
            "num_turns": len(turn_prompts),
            "manual_review_required": True,
            "overall_score": None,
            "num_requests": 0,
            "num_parse_failed": 0,
            "evaluation": raw_results,
        }

    scores = _scores(str(raw_results[0])) if raw_results else []
    return {
        "suite": suite,
        "subset": subset,
        "num_turns": len(turn_prompts),
        "scores": scores,
        "overall_score": round(sum(scores) / len(scores), _DECIMALS) if scores else None,
        "manual_review_required": False,
        "num_requests": len(raw_results),
        "num_parse_failed": int(not scores),
        "evaluation": raw_results,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Report the basic suite's mean across edit types as ``overall_score`` (step2_typescore.py's type scores; the
    ImgEdit paper's Overall is their mean) and UGE's average on its own (get_average_score.py:15-25).

    Multi-turn documents have no score and are only counted.
    """
    type_items: dict[str, list[float]] = defaultdict(list)
    uge_items: list[float] = []
    multiturn_not_judged = unscored = 0

    for row in results:
        if row.get("manual_review_required"):
            multiturn_not_judged += 1
            continue
        score = row.get("overall_score")
        if score is None:
            unscored += 1
            continue
        if row["suite"] == "uge":
            uge_items.append(score)
        else:
            type_items[row["subset"]].append(score)

    if multiturn_not_judged:
        logger.info(
            "imgedit: multi-turn documents are generated turn by turn and not judged, %d in this run (summary: "
            "num_multiturn_not_judged); ImgEdit has no evaluation script for its multi-turn suite, which is judged "
            "by hand",
            multiturn_not_judged,
        )
    type_scores = {name: round(sum(items) / len(items), _DECIMALS) for name, items in sorted(type_items.items())}
    return {
        "overall_score": round(sum(type_scores.values()) / len(type_scores), _DECIMALS) if type_scores else None,
        "type_scores": type_scores,
        "uge_score": round(sum(uge_items) / len(uge_items), _DECIMALS) if uge_items else None,
        "num_evaluated": len(results),
        "num_basic_scored": sum(len(items) for items in type_items.values()),
        "num_uge_scored": len(uge_items),
        "num_unscored": unscored,
        "num_multiturn_not_judged": multiturn_not_judged,
        "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
        "num_judge_parse_failed": sum(r.get("num_parse_failed", 0) for r in results),
    }
