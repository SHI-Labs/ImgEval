"""Golden-test probe: records what the framework passes to each hook (the benchmark hook contract).

Every hook takes `**kwargs`, so the framework hands it everything it offers; the call shapes are appended as JSON
lines to the file named by `GOLDEN_PROBE_LOG`.
"""

from __future__ import annotations

import json
import os
import random
from typing import Any


def _record(hook: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    log_path = os.environ.get("GOLDEN_PROBE_LOG")
    if not log_path:
        return
    context = kwargs.get("context") or {}
    entry = {
        "hook": hook,
        "args": [type(arg).__name__ for arg in args],
        "kwargs": sorted(kwargs),
        "context_keys": sorted(context) if isinstance(context, dict) else type(context).__name__,
        "benchmark_args": kwargs.get("benchmark_args"),
    }
    with open(log_path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(entry, sort_keys=True) + "\n")


def doc_to_generation_plan(doc: dict[str, Any], *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    _record("doc_to_generation_plan", (doc, *args), kwargs)
    return [{"prompt": doc["prompt"], "images": []}]


def doc_is_judged(doc: dict[str, Any], *args: Any, **kwargs: Any) -> bool:
    _record("doc_is_judged", (doc, *args), kwargs)
    return True


def process_request(doc: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
    _record("process_request", (doc, *args), kwargs)
    image_paths = args[0] if args else kwargs["image_paths"]
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_path", "image_path": image_paths[0]},
                    # Drawn from the global `random`: reproducible only because evaluation seeds it.
                    {"type": "text", "text": f"Rate from 1 to 5. Variant {random.choice('ABCDEFGH')}."},
                ],
            }
        ]
    }


def process_results(doc: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
    _record("process_results", (doc, *args), kwargs)
    results = kwargs.get("results") or (args[0] if args else [])
    return {"overall_score": float(len(results)), "num_requests": len(results), "num_parse_failed": 0}


def aggregate_results(results: list[dict[str, Any]], *args: Any, **kwargs: Any) -> dict[str, Any]:
    _record("aggregate_results", (results, *args), kwargs)
    return {
        "overall_score": sum(result["overall_score"] for result in results) / max(len(results), 1),
        "num_evaluated": len(results),
        "num_judge_requests": sum(result["num_requests"] for result in results),
        "num_judge_parse_failed": 0,
    }
