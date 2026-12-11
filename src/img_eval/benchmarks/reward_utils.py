"""Shared reward-model hooks for benchmarks.

``reward_group_by`` selects category breakdowns for aggregation.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _is_numeric(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def reward_process_results(
    results: list[float | None],
    doc: dict[str, Any] | None = None,
    group_by: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Average scored samples in a document; exclude ``None`` (failed requests).

    An entirely failed document has no score. ``group_by`` values are retained for aggregation.
    """
    scores = [float(value) for value in results if value is not None]
    row: dict[str, Any] = {
        "overall_score": _mean(scores) if scores else None,
        "num_samples_scored": len(scores),
        "evaluation": results,
    }
    if len(scores) < len(results):
        row["num_samples_failed"] = len(results) - len(scores)
    if doc is not None and group_by:
        for key in group_by:
            if key in doc:
                raw = doc[key]
                row[key] = str(raw).strip() if isinstance(raw, str) else raw
    return row


def reward_aggregate_results(
    results: list[dict[str, Any]],
    group_by: tuple[str, ...] = (),
    overall_by: str | None = None,
) -> dict[str, Any]:
    """Aggregate scores across documents and optional ``group_by`` categories.

    With ``overall_by``, each group has equal weight in ``overall_score``.
    """
    scores = [float(row["overall_score"]) for row in results if _is_numeric(row.get("overall_score"))]
    summary: dict[str, Any] = {
        "overall_score": _mean(scores) if scores else None,  # nothing scored: no score, not 0.0
        "num_evaluated": len(scores),
    }
    num_failed = sum(int(row.get("num_samples_failed", 0)) for row in results)
    if num_failed:
        summary["num_samples_failed"] = num_failed

    for key in group_by:
        group_scores: dict[str, list[float]] = defaultdict(list)
        for row in results:
            group_val = row.get(key)
            if group_val is None:
                continue
            label = str(group_val).strip()
            if not label:
                continue
            raw_score = row.get("overall_score")
            if _is_numeric(raw_score):
                group_scores[label].append(float(raw_score))

        if group_scores:
            summary[f"{key}_scores"] = {
                label: {
                    "overall_score": _mean(vals),
                    "num_evaluated": len(vals),
                }
                for label, vals in sorted(group_scores.items())
            }

    if overall_by is not None:
        groups = summary.get(f"{overall_by}_scores", {})
        summary["overall_score"] = _mean([group["overall_score"] for group in groups.values()]) if groups else None
    return summary
