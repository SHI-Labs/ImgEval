from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

from PIL import Image

GenerationRequestType: TypeAlias = Literal["generate_image", "edit_image"]


@dataclass(frozen=True)
class GeneratedImageRef:
    sample_id: str


@dataclass(frozen=True)
class PreviousTurnOutput:
    """Sentinel referencing a previous turn's generated output in a generation plan."""

    turn: int = -1  # -1 = immediately previous turn; 0-indexed otherwise


@dataclass(frozen=True, eq=False)
class DatasetImageRef:
    """Lazy dataset image reference resolved before a model sees its request.

    Plans retain refs rather than decoded pixels, so memory need not grow with dataset size.
    """

    load: Callable[[], Image.Image]
    # Stored image bytes, when available, contribute to the generated image's input digest.
    stored: Callable[[], Any] | None = None


@dataclass(frozen=True)
class ConditioningImage:
    role: str
    image: str | Image.Image | GeneratedImageRef | DatasetImageRef
