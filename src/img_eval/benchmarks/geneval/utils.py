"""GenEval (djghosh13/geneval) benchmark hooks.

Scoring is delegated to the ``geneval_detector`` reward backend which
re-implements the original detector-based rubric using HF Mask2Former +
open_clip ViT-L-14. All ``include``/``exclude``/``tag`` metadata is
fetched directly from the HF dataset by the backend (keyed on prompt).
"""

from __future__ import annotations

from typing import Any


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"prompt": str(doc["prompt"]).strip()}]
