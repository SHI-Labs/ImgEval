"""Shared request handling for API adapters: bounded concurrency and retries."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

from PIL import Image

from img_eval.inference.base import Instance, Refusal

logger = logging.getLogger(__name__)

T = TypeVar("T")


def call_with_retry(call: Callable[[], T], max_retries: int, retry_delay: float, description: str) -> T:
    """``call()``, tried up to ``max_retries`` times, ``retry_delay`` seconds apart; the last failure is raised.

    This is for requests that fail (rate limit, timeout, server error): a persistent failure stops the run. A request
    the provider refused has not failed: ``call`` returns a ``Refusal`` for it, and it is not asked again.
    """
    for attempt in range(max_retries):
        try:
            return call()
        except Exception as exc:
            logger.warning("Attempt %d/%d failed for %.80s: %s", attempt + 1, max_retries, description, exc)
            if attempt == max_retries - 1:
                raise RuntimeError(f"All {max_retries} attempts failed for: {description}") from exc
            time.sleep(retry_delay)
    raise RuntimeError(f"max_retries must be at least 1, got {max_retries}")


def generate_concurrently(
    requests: Sequence[Instance],
    generate_one: Callable[[Instance], Image.Image | Refusal],
    max_concurrent_requests: int,
) -> list[Image.Image | Refusal]:
    """``generate_one(request)`` for every request, in request order, at most ``max_concurrent_requests`` at a time."""
    with ThreadPoolExecutor(max_workers=min(len(requests), max_concurrent_requests)) as pool:
        return list(pool.map(generate_one, requests))
