"""Logging configuration helpers."""

from __future__ import annotations

import logging
import os
import re
import sys
import warnings
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_IGNORED_STDERR_SNIPPETS = (
    "SwigPyPacked has no __module__ attribute",
    "SwigPyObject has no __module__ attribute",
    "swigvarlink has no __module__ attribute",
)

_ANSI_RESET = "\x1b[0m"
_ANSI_DIM_GRAY = "\x1b[90m"
_ANSI_INFO_GREEN = "\x1b[32m"
_ANSI_WARN_YELLOW = "\x1b[33m"
_ANSI_ERROR_RED = "\x1b[31m"
_ANSI_STAGE = "\x1b[1;35m"
_ANSI_KEY_BLUE = "\x1b[94m"
_ANSI_DONE_GREEN = "\x1b[1;32m"
_ANSI_URL = "\x1b[4;94m"

_STAGE_RE = re.compile(r"\[(GENERATION|EVALUATION)\]")
_BULLET_KEY_RE = re.compile(r"(^\s*-\s+)([^:\n]+?)(\s*:\s*)", flags=re.MULTILINE)
_STATUS_DONE_RE = re.compile(r"\bDONE\b")
_URL_RE = re.compile(r"https?://[^\s]+")
# scheme://user:password@host...: the user information, up to the last "@" of the authority (a password may hold "@").
_URL_USERINFO_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*://)[^/?#]*@")


def redact_url_credentials(url: str) -> str:
    """Remove URL user info, including passwords, before writing logs or run records."""
    return _URL_USERINFO_RE.sub(r"\1<redacted>@", url)

# Strip ANSI CSI color escapes from stored logs and error summaries.
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

# Judge-response JSONL path shared by the log writer and reply cache.
JUDGE_RESPONSE_LOG_ENV = "IMG_EVAL_JUDGE_RESPONSE_LOG"


class _FilteredStderr:
    """Wrapper stream that drops known noisy stderr lines."""

    def __init__(self, wrapped: Any, ignored_snippets: tuple[str, ...]) -> None:
        self._wrapped = wrapped
        self._ignored_snippets = ignored_snippets

    def write(self, data: str) -> int:
        if any(snippet in data for snippet in self._ignored_snippets):
            return len(data)
        return self._wrapped.write(data)

    def flush(self) -> None:
        self._wrapped.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._wrapped, "isatty", lambda: False)())

    def fileno(self) -> int:
        return self._wrapped.fileno()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


def _write_console_message(message: str, stream: Any) -> None:
    """Write one console log line without corrupting active tqdm bars."""
    try:
        from tqdm.auto import tqdm

        from img_eval.utils.progress import is_tqdm_progress_active

        if is_tqdm_progress_active():
            target_stream = stream._wrapped if isinstance(stream, _FilteredStderr) else stream
            tqdm.write(message, file=target_stream)
            target_stream.flush()
            return
    except Exception:
        pass

    stream.write(f"{message}\n")
    stream.flush()


class _TqdmAwareConsoleHandler(logging.StreamHandler):
    """Console handler that routes writes through tqdm when available."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
            self.acquire()
            try:
                _write_console_message(message, stream=self.stream)
            finally:
                self.release()
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)


def install_stderr_noise_filter() -> None:
    """Suppress known unstructured third-party stderr lines."""
    current = sys.stderr
    if isinstance(current, _FilteredStderr):
        return
    sys.stderr = _FilteredStderr(current, _IGNORED_STDERR_SNIPPETS)


def is_main_process() -> bool:
    local_rank = os.getenv("LOCAL_RANK")
    if local_rank is not None:
        return local_rank == "0"

    rank = os.getenv("RANK")
    if rank is not None:
        return rank == "0"

    return True


def _install_warning_bridge() -> None:
    """Route Python warnings through logging."""

    def _showwarning(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: object | None = None,
        line: str | None = None,
    ) -> None:
        _ = (file, line)
        text = str(message)
        if issubclass(category, DeprecationWarning) and "has no __module__ attribute" in text:
            return
        logging.getLogger("py.warnings").warning("%s:%s: %s: %s", filename, lineno, category.__name__, text)

    warnings.showwarning = _showwarning


def _supports_color(stream: Any) -> bool:
    if os.getenv("NO_COLOR") is not None:
        return False
    if os.getenv("TERM") == "dumb":
        return False
    return bool(getattr(stream, "isatty", lambda: False)())


def _colorize_level(levelname: str, levelno: int) -> str:
    if levelno >= logging.ERROR:
        color = _ANSI_ERROR_RED
    elif levelno >= logging.WARNING:
        color = _ANSI_WARN_YELLOW
    else:
        color = _ANSI_INFO_GREEN
    return f"{color}{levelname}{_ANSI_RESET}"


def _colorize_message(message: str) -> str:
    colored = _STAGE_RE.sub(lambda m: f"{_ANSI_STAGE}{m.group(0)}{_ANSI_RESET}", message)
    colored = _STATUS_DONE_RE.sub(lambda m: f"{_ANSI_DONE_GREEN}{m.group(0)}{_ANSI_RESET}", colored)
    colored = _BULLET_KEY_RE.sub(
        lambda m: f"{m.group(1)}{_ANSI_KEY_BLUE}{m.group(2)}{m.group(3)}{_ANSI_RESET}",
        colored,
    )
    return _URL_RE.sub(lambda m: f"{_ANSI_URL}{m.group(0)}{_ANSI_RESET}", colored)


class _ColorFormatter(logging.Formatter):
    """Simple ANSI formatter with subtle semantic highlighting."""

    def __init__(self, use_color: bool) -> None:
        super().__init__(datefmt="%m/%d/%y %H:%M:%S")
        self._use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        asctime = self.formatTime(record, self.datefmt)
        level = f"{record.levelname:<7}"
        message = record.getMessage()

        if self._use_color:
            asctime = f"{_ANSI_DIM_GRAY}{asctime}{_ANSI_RESET}"
            level = _colorize_level(level, record.levelno)
            message = _colorize_message(message)

        output = f"[{asctime}] {level} {message}"
        if record.exc_info:
            output = f"{output}\n{self.formatException(record.exc_info)}"
        if record.stack_info:
            output = f"{output}\n{self.formatStack(record.stack_info)}"
        return output


def log_key_values(logger: logging.Logger, title: str, rows: Iterable[tuple[str, Any]]) -> None:
    """Log an aligned key-value block with a single log prefix."""
    materialized = [(key, str(value)) for key, value in rows]
    if not materialized:
        logger.info("%s", title)
        return
    key_width = max(len(key) for key, _ in materialized)
    lines = "\n".join(f"  - {key.ljust(key_width)} : {value}" for key, value in materialized)
    logger.info("%s\n%s", title, lines)


def setup_logging(level: str = "INFO") -> None:
    """Configure console logging; ``run_log`` adds each run bundle's log file.

    Avoid importing transformers here: it reads progress settings on import.
    """
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    main_process = is_main_process()

    root = logging.getLogger()
    root.setLevel(resolved_level)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    _install_warning_bridge()

    console_stream = sys.stderr
    use_color = _supports_color(console_stream)

    console_handler = _TqdmAwareConsoleHandler(stream=console_stream)
    console_handler.setLevel(resolved_level if main_process else max(resolved_level, logging.WARNING))
    console_handler.setFormatter(_ColorFormatter(use_color=use_color))
    root.addHandler(console_handler)

    noisy_level = max(resolved_level, logging.WARNING)
    logging.getLogger("httpx").setLevel(noisy_level)
    logging.getLogger("httpcore").setLevel(noisy_level)
    # openai 3 sends its requests with httpx2 / httpcore2, which log one INFO line per request under their own names.
    logging.getLogger("httpx2").setLevel(noisy_level)
    logging.getLogger("httpcore2").setLevel(noisy_level)
    logging.getLogger("openai").setLevel(noisy_level)
    logging.getLogger("transformers").setLevel(noisy_level)
    logging.getLogger("diffusers").setLevel(noisy_level)
    logging.getLogger("py.warnings").setLevel(noisy_level)


def _file_handler(path: Path, level: int) -> logging.FileHandler:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter(fmt="[%(asctime)s] %(levelname)-7s %(name)s %(message)s", datefmt="%m/%d/%y %H:%M:%S")
    )
    return handler


def append_to_run_log(path: Path, level: int, name: str, message: str) -> None:
    """Append one record to the run log ``path`` as the logger ``name`` would have written it there, without sending
    it to the console: for a line the caller has logged while no run log was open."""
    handler = _file_handler(path, level)
    try:
        handler.emit(logging.LogRecord(name, level, "", 0, message, None, None))
    finally:
        handler.close()


@contextmanager
def run_log(path: Path) -> Iterator[None]:
    """Direct main-process log records to ``path`` for this block, then restore prior file handlers."""
    root = logging.getLogger()
    previous = [handler for handler in root.handlers if isinstance(handler, logging.FileHandler)]
    for handler in previous:
        root.removeHandler(handler)
    current = _file_handler(path, root.level) if is_main_process() else None
    if current is not None:
        root.addHandler(current)
    try:
        yield
    finally:
        if current is not None:
            root.removeHandler(current)
            current.close()
        for handler in previous:
            root.addHandler(handler)


def quiet_progress_bars() -> None:
    """Turn off the progress bars of diffusers / transformers if they are loaded (diffusers ignores the env var)."""
    for module_name in ("diffusers.utils.logging", "transformers.utils.logging"):
        module = sys.modules.get(module_name)
        if module is not None:
            module.disable_progress_bar()
