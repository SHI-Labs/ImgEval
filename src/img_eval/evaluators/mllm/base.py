"""Generic interfaces and request/response models for image scorers."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from img_eval.utils.progress import ProgressSink

ChatMessage = dict[str, Any]


@dataclass(frozen=True)
class ScoringRequest:
    """Generic scoring request item."""

    request_id: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class ScoringResponse:
    """Generic scoring response item."""

    request_id: str
    text: str
    score: float | None = None
    logprobs: Any | None = None
    error: str | None = None
    attempts: int = 1  # times the request has been sent: more than 1 after parse-retry rounds
    truncated: bool = False  # the reply reached max_tokens (or the server's limit) before it finished


class BaseScorer(abc.ABC):
    """Abstract benchmark-agnostic scorer interface."""

    is_reward_scorer: bool = False

    def close(self) -> None:
        """Release optional resources and serving runtime."""

    @abc.abstractmethod
    def generate_batch(
        self,
        requests: list[ScoringRequest],
        progress: ProgressSink | None = None,
    ) -> list[ScoringResponse]:
        """Run batched chat completions and return outputs aligned by request id."""
