"""Failure reporting: the one place that turns an exception into what the user reads.

Stages raise one exception with context ("Generation failed for <model> on <benchmark>") chained to the original
error; the CLI reports it once with ``report_failure``.
"""

from __future__ import annotations

import logging
import os


def rank_context() -> str:
    """``rank=<r> local_rank=<l> pid=<p>``, to tell distributed workers' messages apart."""
    rank = os.getenv("RANK", "0")
    return f"rank={rank} local_rank={os.getenv('LOCAL_RANK', rank)} pid={os.getpid()}"


def _raised_from(exc: BaseException) -> BaseException | None:
    """The exception ``exc`` came from, as a traceback shows the chain: its cause, else the exception that was being
    handled when it was raised, unless its raiser suppressed that one (``raise ... from None``)."""
    if exc.__cause__ is not None:
        return exc.__cause__
    return None if exc.__suppress_context__ else exc.__context__


def root_cause(exc: BaseException) -> BaseException:
    """The exception the failure began with: the end of the chain that leads from ``exc`` to what it was raised from.

    A suppressed exception does not belong to that chain when it ends there: it is a by-product of how a library
    reported the failure. ``datasets`` looks into its cache after a failed request to the Hub and re-raises the
    request's error ``from None``, which leaves "Dataset ... is not cached" behind it, for a dataset that was never
    downloaded. A suppressed exception that was itself raised from something is followed: that is where the failure
    began (the Hub's reply, when the library's last word is the cache search that came after it).
    """
    seen: set[int] = set()
    current = exc
    while True:
        seen.add(id(current))
        nxt = _raised_from(current)
        if nxt is None and current.__context__ is not None and _raised_from(current.__context__) is not None:
            nxt = current.__context__
        if nxt is None or id(nxt) in seen:
            return current
        current = nxt


def _debug_details(exc: BaseException) -> list[str]:
    """``debug_payload`` facts attached by the framework (e.g. which benchmark hook failed, on which doc)."""
    lines: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        payload = getattr(current, "debug_payload", None)
        if isinstance(payload, dict):
            lines.extend(f"  {key}: {value}" for key, value in payload.items())
        current = _raised_from(current)
    return lines


def report_failure(logger: logging.Logger, title: str, exc: BaseException) -> None:
    """Log one failure once: the full traceback, the framework's details, and the root cause as the last line."""
    logger.error("%s: %s", title, exc, exc_info=(type(exc), exc, exc.__traceback__))
    details = _debug_details(exc)
    if details:
        logger.error("Details:\n%s", "\n".join(details))
    root = root_cause(exc)
    if root is not exc:
        logger.error("==> Root cause: %s: %s", type(root).__name__, root)
