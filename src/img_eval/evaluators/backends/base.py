"""Inference backend abstractions for evaluator runtimes."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from img_eval.utils.progress import ProgressSink

BackendOperation = Literal["chat_completion", "reward_score"]


@dataclass(frozen=True)
class BackendRequest:
    """Generic backend request payload."""

    request_id: str
    operation: BackendOperation
    payload: dict[str, Any]


@dataclass(frozen=True)
class BackendResponse:
    """Generic backend response payload."""

    request_id: str
    operation: BackendOperation
    text: str | None = None
    score: float | None = None
    raw: Any | None = None
    logprobs: Any | None = None
    error: str | None = None


class BaseBackend(abc.ABC):
    """Abstract inference backend used by evaluator task logic."""

    def close(self) -> None:
        """Release optional backend resources."""

    @abc.abstractmethod
    def supports_operation(self, operation: BackendOperation) -> bool:
        """Whether this backend supports the requested operation."""

    @abc.abstractmethod
    def infer_batch(
        self,
        requests: list[BackendRequest],
        progress: ProgressSink | None = None,
    ) -> list[BackendResponse]:
        """Run a batch request and return responses aligned by request id."""
