from __future__ import annotations

from typing import Any


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"prompt": str(doc["prompts"]).strip()}]
