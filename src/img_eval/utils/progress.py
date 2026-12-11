"""Unified tqdm-style progress reporting for generation and evaluation stages."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import IO, Any, Protocol

from tqdm.auto import tqdm

logger = logging.getLogger(__name__)

_ACTIVE_TQDM_BARS = 0
_ACTIVE_TQDM_BARS_LOCK = threading.Lock()
# In plain-log mode a stage reports progress every 100 items, and at least every five minutes while it advances.
_LOG_EVERY_N = 100
_LOG_EVERY_S = 300.0


def _is_truthy_env(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


class ProgressSink(Protocol):
    """Per-stage progress sink used by model/benchmark internals."""

    def update(self, advance: int = 1) -> None:
        """Increment completed count."""

    def message(self, text: str) -> None:
        """Emit progress-scoped message."""


def _mark_tqdm_bar_started() -> None:
    global _ACTIVE_TQDM_BARS
    with _ACTIVE_TQDM_BARS_LOCK:
        _ACTIVE_TQDM_BARS += 1


def _mark_tqdm_bar_stopped() -> None:
    global _ACTIVE_TQDM_BARS
    with _ACTIVE_TQDM_BARS_LOCK:
        _ACTIVE_TQDM_BARS = max(0, _ACTIVE_TQDM_BARS - 1)


def is_tqdm_progress_active() -> bool:
    """Return whether at least one tqdm progress bar is currently active."""
    with _ACTIVE_TQDM_BARS_LOCK:
        return _ACTIVE_TQDM_BARS > 0


class StageProgress(ProgressSink):
    """Stage-scoped progress handle."""

    def __init__(
        self,
        stage: str,
        total: int | None,
        unit: str,
        use_tqdm: bool,
        stream: IO[str],
        log: logging.Logger,
    ) -> None:
        self.stage = stage
        self.current = 0
        self.total = total
        self.unit = unit
        self._use_tqdm = use_tqdm
        self._stream = stream
        self._log = log
        self._bar: Any | None = None
        self._start_ts = time.monotonic()
        self._last_log_ts = self._start_ts
        self._last_logged_count = -1
        self._finished = False

    def _elapsed_s(self) -> float:
        return time.monotonic() - self._start_ts

    def _count_repr(self) -> str:
        total = str(self.total) if self.total is not None else "?"
        return f"{self.current}/{total}"

    def _stage_label(self) -> str:
        return self.stage.upper()

    def _log_line(self, prefix: str, message: str | None = None) -> None:
        base = f"[{self._stage_label()}] {prefix}: {self._count_repr()} (elapsed {self._elapsed_s():.1f}s)"
        if message:
            base = f"{base} - {message}"
        self._log.info(base)
        self._last_log_ts = time.monotonic()

    @staticmethod
    def _bar_format(total: int | None) -> str:
        if total is None:
            return "{desc:<12} {n_fmt} [{elapsed}, {rate_fmt}]"
        return "{desc:<12} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"

    def _bar_message(self, text: str) -> str:
        trimmed = " ".join(text.split())
        if len(trimmed) <= 60:
            return trimmed
        return f"{trimmed[:57]}..."

    def _should_log_progress(self) -> bool:
        if self.current <= 0 or self.current == self._last_logged_count:
            return False
        if self._last_logged_count < 0:
            return True
        if self.total is not None and self.current >= self.total:
            return True
        if time.monotonic() - self._last_log_ts >= _LOG_EVERY_S:
            return True
        return (self.current - self._last_logged_count) >= _LOG_EVERY_N

    def start(self) -> None:
        if self._use_tqdm:
            self._bar = tqdm(
                total=self.total,
                desc=self._stage_label(),
                unit=self.unit,
                dynamic_ncols=True,
                mininterval=0.2,
                file=self._stream,
                leave=True,
                bar_format=self._bar_format(self.total),
            )
            _mark_tqdm_bar_started()
            return
        self._log_line("START")

    def update(self, advance: int = 1) -> None:
        """Increment completed count by ``advance`` (never past the total)."""
        if advance < 0:
            raise ValueError("advance must be non-negative")
        current = self.current + advance
        if self.total is not None and current > self.total:
            current = self.total

        delta = current - self.current
        self.current = current

        if delta == 0:
            return

        if self._bar is not None:
            if self.total is not None and current >= self.total:
                self._bar.n = self.total
            else:
                self._bar.update(delta)
            return

        if self._should_log_progress():
            self._log_line("PROGRESS")
            self._last_logged_count = self.current

    def message(self, text: str) -> None:
        """Emit a stage-scoped informational line."""
        if self._bar is not None:
            self._bar.set_postfix_str(self._bar_message(text), refresh=False)
            return
        self._log_line("INFO", message=text)

    def done(self) -> None:
        """Close stage and emit terminal done log."""
        if self._finished:
            return
        self._finished = True

        if self._bar is not None:
            self._bar.close()
            self._bar = None
            _mark_tqdm_bar_stopped()

        self._log_line("DONE")


class ProgressReporter:
    """Creates stage progress handles: a tqdm bar on a terminal (unless ``CI`` is set), plain log lines otherwise."""

    def __init__(self, use_tqdm: bool | None = None, log: logging.Logger | None = None) -> None:
        self.stream = sys.stderr
        auto_use_tqdm = bool(getattr(self.stream, "isatty", lambda: False)()) and not _is_truthy_env(os.getenv("CI"))
        self.use_tqdm = auto_use_tqdm if use_tqdm is None else use_tqdm
        self.log = log or logger

    @contextmanager
    def stage(self, stage: str, total: int | None = None, unit: str = "item") -> Iterator[StageProgress]:
        """Create one stage scope with start/done lifecycle logs."""
        handle = StageProgress(
            stage=stage, total=total, unit=unit, use_tqdm=self.use_tqdm, stream=self.stream, log=self.log
        )
        handle.start()
        try:
            yield handle
        finally:
            handle.done()
