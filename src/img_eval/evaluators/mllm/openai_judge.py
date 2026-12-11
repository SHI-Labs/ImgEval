"""Unified OpenAI-compatible MLLM judge for local vLLM and remote APIs."""

from __future__ import annotations

import asyncio
import atexit
import base64
import hashlib
import importlib.util
import ipaddress
import json
import logging
import os
import random
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import requests
import yaml
from PIL import Image

from img_eval.config import JudgeConfig, MLLMJudgeAPIConfig
from img_eval.evaluators.mllm.base import BaseScorer, ChatMessage, ScoringRequest, ScoringResponse
from img_eval.utils.logging import ANSI_ESCAPE_RE, JUDGE_RESPONSE_LOG_ENV, log_key_values, redact_url_credentials

if TYPE_CHECKING:
    from openai import AsyncOpenAI

    from img_eval.utils.progress import ProgressSink

logger = logging.getLogger(__name__)

# Image types OpenAI-compatible chat endpoints (OpenAI, vLLM) accept in data URIs.
_JUDGE_IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})


class _EventLoopThread:
    """Keep one judge event loop on a dedicated thread.

    AsyncOpenAI connections and client shutdown must use the same loop, even when a caller already runs one.
    """

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._loop.set_exception_handler(self._report_loop_error)
        # True once the thread that waits in run() was interrupted (Ctrl-C, SIGTERM): the work on the loop is being
        # stopped, and nothing may be sent any more.
        self.interrupted = False
        self._thread = threading.Thread(target=self._loop.run_forever, name="img_eval-judge-loop", daemon=True)
        self._thread.start()

    def run(self, coro: Any) -> Any:
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result()
        except BaseException:
            if not future.done():
                # The caller was interrupted while it waited (Ctrl-C, SIGTERM). What runs on the loop, a batch and its
                # requests in flight, is stopped before the caller goes on: a request left running would fail, and
                # warn, once the caller closes its client.
                self.interrupted = True
                future.cancel()
                self._stop_tasks()
            raise

    def _stop_tasks(self) -> None:
        stopped = asyncio.run_coroutine_threadsafe(self._cancel_tasks(), self._loop)
        try:
            stopped.result(timeout=_CANCEL_TIMEOUT_S + 1.0)
        except TimeoutError:
            logger.debug("The judge's event loop was still busy %.0f s after the interrupt", _CANCEL_TIMEOUT_S + 1.0)

    @staticmethod
    async def _cancel_tasks() -> None:
        """Cancel the tasks on the loop until none is left (or ``_CANCEL_TIMEOUT_S`` have passed).

        One ``cancel()`` per task is not enough. A task that awaits another one hands its cancellation over to it,
        and that one can absorb it: under the HTTP client, anyio's ``connect_tcp`` cancels its own task once a
        connection is made, and a cancellation that reaches the task in the same loop cycle is taken for anyio's own
        and swallowed. The request then goes on, and the worker that waited for it is no longer cancelled either. So
        every task still alive is cancelled again, on each of the next loop cycles first: a request that absorbed a
        cancellation while it connected is caught before it writes to its connection.
        """
        current = asyncio.current_task()
        deadline = time.monotonic() + _CANCEL_TIMEOUT_S
        passes = 0
        while time.monotonic() < deadline:
            tasks = [task for task in asyncio.all_tasks() if task is not current]
            if not tasks:
                return
            for task in tasks:
                task.cancel()
            passes += 1
            await asyncio.sleep(0 if passes <= _CANCEL_PASSES_ON_CONSECUTIVE_CYCLES else 0.01)

    def _report_loop_error(self, loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        if self.interrupted:
            # What an interrupted batch leaves behind (a request that failed as its client was closed, a task that
            # could not be ended) is of no use to the user, who stopped the run.
            logger.debug("On the judge's event loop after the interrupt: %s", context.get("message"))
            return
        loop.default_exception_handler(context)

    def stop(self) -> None:
        if self._loop.is_closed():
            return
        if self.interrupted:
            self._stop_tasks()  # a request that was still open when its client was closed
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()
        self._loop.close()

_WILDCARD_HOSTS = frozenset({"0.0.0.0", "::", "[::]"})

# Retry startup if concurrent judges choose the same configured port.
_SERVER_START_ATTEMPTS = 3
# vLLM can finish startup after a port race without serving; allow a short grace period.
_SERVING_GRACE_S = 30.0
# Drop idle HTTP connections before the server closes them to avoid reusing one as it expires.
_IDLE_CONNECTION_EXPIRY_S = 1.0
# How long an interrupted judge goes on cancelling its requests before it leaves them to the closing of their
# clients; its first passes run on consecutive loop cycles, the later ones 10 ms apart (_EventLoopThread._cancel_tasks).
_CANCEL_TIMEOUT_S = 2.0
_CANCEL_PASSES_ON_CONSECUTIVE_CYCLES = 20


def _http_client() -> Any:
    """The judge's HTTP client: the OpenAI SDK's defaults, except that a connection idle for 1 s is not reused."""
    import httpx
    from openai import DefaultAsyncHttpxClient

    return DefaultAsyncHttpxClient(
        limits=httpx.Limits(max_connections=1000, max_keepalive_connections=100,
                            keepalive_expiry=_IDLE_CONNECTION_EXPIRY_S)
    )


class _PortTakenError(RuntimeError):
    """Raised when another process wins the vLLM port while this judge starts."""


# vLLM runs in its own process session; stop live servers at exit, including after SIGTERM.
_LIVE_SERVERS: set[subprocess.Popen[str]] = set()


def _terminate_process_group(process: subprocess.Popen[str]) -> None:
    _LIVE_SERVERS.discard(process)
    if process.poll() is not None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
        process.wait(timeout=20)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        logger.warning("Timed out stopping vLLM judge server; sending SIGKILL")
        try:
            if hasattr(os, "killpg"):
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            process.wait(timeout=10)
        except Exception as exc:
            logger.warning("Failed to force-stop vLLM judge server: %s", exc)


@atexit.register
def _stop_live_servers() -> None:
    for process in list(_LIVE_SERVERS):
        _terminate_process_group(process)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _lock_port(port: int) -> int | None:
    """Claim ``port`` across local judges until vLLM binds it.

    The lock prevents port races from sending requests to the wrong server.
    """
    try:
        import fcntl
    except ImportError:  # not POSIX: no claim, the bind probe alone decides
        return -1
    path = Path(tempfile.gettempdir()) / f"img_eval_judge_port_{port}.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # released when the fd closes, also if the process dies
    except OSError:
        os.close(fd)
        return None
    return fd


def _bind_probe(host: str, port: int) -> int | None:
    """Bind ``host:port`` (0: any free port) and release it; the bound port, or None if it is taken."""
    address = host.strip("[]")
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((address, port))
        except OSError:
            return None
        return int(sock.getsockname()[1])


@dataclass(frozen=True)
class _RemoteEndpointRuntime:
    """Resolved remote endpoint runtime for one OpenAI-compatible client."""

    model: str
    base_url: str
    max_retries: int
    concurrency: int
    client: Any
    extra_body: dict[str, Any] | None = None

    @property
    def display_url(self) -> str:
        """``base_url`` for logs, records and errors: without the user name and password it may carry."""
        return redact_url_credentials(self.base_url)


def _extract_completion_text(completion: Any) -> str:
    choices = getattr(completion, "choices", None)
    if not choices:
        return ""

    message = getattr(choices[0], "message", None)
    if message is None:
        return ""

    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        fragments: list[str] = []
        for part in content:
            text: str = ""
            if isinstance(part, str):
                text = part
            elif isinstance(part, dict):
                maybe_text = part.get("text")
                if maybe_text is not None:
                    text = str(maybe_text)
            else:
                maybe_text = getattr(part, "text", None)
                if maybe_text is not None:
                    text = str(maybe_text)
            text = text.strip()
            if text:
                fragments.append(text)
        return "\n".join(fragments)
    # Some thinking models put the answer in reasoning_content when content is absent.
    if content is None:
        if getattr(choices[0], "finish_reason", None) == "length":
            # A truncated reasoning trace is not an answer, even if it contains words the benchmark parses.
            return ""
        for attr in ("reasoning_content", "reasoning"):
            reasoning = getattr(message, attr, None)
            if isinstance(reasoning, str) and reasoning.strip():
                return reasoning.strip()
        return ""
    return str(content).strip()


# OpenAI-compatible servers can reject max_tokens for context/output limits or unsupported parameters.
_MAX_TOKENS_REFUSAL_RE = re.compile(
    r"max_tokens|max_completion_tokens|output tokens|maximum context length", re.IGNORECASE
)
# A prompt-sized refusal applies only to this request; shorter prompts may still fit the limit.
_PROMPT_SIZED_REFUSAL_RE = re.compile(r"prompt|input tokens|in the messages", re.IGNORECASE)


def _refuses_max_tokens(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) in (400, 422) and _MAX_TOKENS_REFUSAL_RE.search(str(exc)) is not None


def _extract_completion_logprobs(completion: Any) -> list[dict[str, Any]] | None:
    """Extract each token's ``token``, ``logprob`` and ``top_logprobs``; return None if unavailable."""
    choices = getattr(completion, "choices", None)
    if not choices:
        return None
    logprobs_obj = getattr(choices[0], "logprobs", None)
    if logprobs_obj is None:
        return None
    content_list = getattr(logprobs_obj, "content", None)
    if not content_list:
        return None
    result: list[dict[str, Any]] = []
    for item in content_list:
        token = getattr(item, "token", None)
        logprob = getattr(item, "logprob", None)
        top_lps = getattr(item, "top_logprobs", None) or []
        result.append({
            "token": str(token) if token is not None else "",
            "logprob": float(logprob) if logprob is not None else 0.0,
            "top_logprobs": [
                {"token": str(getattr(tp, "token", "")), "logprob": float(getattr(tp, "logprob", 0.0))}
                for tp in top_lps
            ],
        })
    return result


def _request_fingerprint(chat_payload: dict[str, Any]) -> str:
    """What a logged reply answered: model, messages (images as their data URIs) and sampling settings."""
    canonical = json.dumps(chat_payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _image_url_part(url: str, detail: Any = None) -> dict[str, Any]:
    """An OpenAI image part. A request part's ``detail`` (``low`` / ``high`` / ``auto``: the resolution an OpenAI model
    looks at; vLLM ignores it) is kept, as an official script that asks for ``low`` sends it."""
    image_url: dict[str, Any] = {"url": url}
    if detail is not None:
        image_url["detail"] = detail
    return {"type": "image_url", "image_url": image_url}


@dataclass(frozen=True)
class _LoggedReply:
    fingerprint: str
    text: str
    logprobs: list[dict[str, Any]] | None
    truncated: bool = False


def _logged_reply_truncated(record: dict[str, Any]) -> bool:
    """Whether a judge_responses.jsonl record's reply reached its token limit (``raw_completion``: the server's)."""
    raw = record.get("raw_completion")
    choices = raw.get("choices") if isinstance(raw, dict) else None
    return bool(choices) and isinstance(choices[0], dict) and choices[0].get("finish_reason") == "length"


class OpenAIJudge(BaseScorer):
    """Judge wrapper that always uses ``AsyncOpenAI`` as the chat client."""

    def __init__(self, cfg: JudgeConfig) -> None:
        self.cfg = cfg
        self._port = 0
        self._base_url = ""
        self._served_model_name: str | None = None
        self._server_process: subprocess.Popen[str] | None = None
        self._server_log_file: IO[str] | None = None
        self._server_log_path: Path | None = None
        self._server_log_offset = 0  # where the current server's output starts in the log
        self._server_alias = ""  # an extra served name unique to this launch (proves the server is ours)
        self._port_lock: int | None = None  # held while our server uses a configured port (see _lock_port)
        self._serve_config_path: Path | None = None
        self._async_clients: list[AsyncOpenAI] = []
        self._remote_endpoints: list[_RemoteEndpointRuntime] = []
        # Parse retries must send a fresh request, not reuse this run's logged answer.
        self._answered: set[str] = set()
        # Cache prompt-independent max_tokens refusals per endpoint.
        self._max_tokens_refused: dict[int, int] = {}
        self._max_tokens_refusal_logged: set[int] = set()
        self._event_loop = _EventLoopThread()
        self._initialize_runtime()

    def _recent_server_logs(self) -> str:
        if self._server_log_path is None or not self._server_log_path.exists():
            return "(no server log available)"
        try:
            lines = self._server_log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError as exc:
            logger.debug("Failed to read vLLM server log %s: %s", self._server_log_path, exc)
            return f"(failed to read server log: {exc})"
        if not lines:
            return "(empty server log)"
        return "\n".join(lines[-80:])

    def _server_log_since_launch(self) -> str:
        if self._server_log_path is None or not self._server_log_path.exists():
            return ""
        with open(self._server_log_path, encoding="utf-8", errors="ignore") as handle:
            handle.seek(self._server_log_offset)
            return handle.read()

    def _server_log_location(self) -> str:
        if self._server_log_path is None:
            return "(no server log available)"
        return str(self._server_log_path)

    def _extract_server_root_cause(self) -> str | None:
        if self._server_log_path is None or not self._server_log_path.exists():
            return None
        try:
            lines = self._server_log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError as exc:
            logger.debug("Failed to read vLLM server log %s: %s", self._server_log_path, exc)
            return None

        cleaned: list[str] = []
        for line in lines[-400:]:
            normalized = ANSI_ESCAPE_RE.sub("", line).strip()
            if normalized:
                cleaned.append(normalized)

        if not cleaned:
            return None

        priority_tokens = (
            "torch.AcceleratorError:",
            "CUDA error:",
            "RuntimeError:",
            "ValueError:",
            "AssertionError:",
        )
        for token in priority_tokens:
            for line in reversed(cleaned):
                if token in line:
                    return line[:500]

        for line in reversed(cleaned):
            if "ERROR" in line and "Traceback" not in line:
                return line[:500]
        return None

    def _configured_local_model(self) -> str:
        model = self.cfg.vllm.serve_config.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()
        return self.cfg.api.model

    def _configured_served_names(self) -> list[str]:
        """The names requests may use: ``served-model-name`` when set, else the served model."""
        serve_config = self.cfg.vllm.serve_config
        names = serve_config.get("served-model-name", serve_config.get("served_model_name"))
        if isinstance(names, str) and names.strip():
            return [names.strip()]
        if isinstance(names, list) and names:
            return [str(name).strip() for name in names]
        return [self._configured_local_model()]

    def _resolve_local_endpoint(self) -> tuple[str, int]:
        """The address vLLM binds: loopback unless public binding is allowed, on a port nothing else listens on."""
        host_value = self.cfg.vllm.serve_config.get("host")
        host = str(host_value).strip() if host_value is not None and str(host_value).strip() else "127.0.0.1"
        # The server has no authentication (api_key=EMPTY): anything but loopback publishes it.
        if not _is_loopback(host):
            if os.environ.get("IMG_EVAL_ALLOW_PUBLIC_VLLM_BIND") != "1":
                raise ValueError(
                    f"vllm.serve_config.host={host!r} would serve the judge beyond this machine with no "
                    "auth (api_key=EMPTY). Set host=127.0.0.1, or set "
                    "IMG_EVAL_ALLOW_PUBLIC_VLLM_BIND=1 if intentional."
                )
            logger.warning("vLLM judge binding publicly to %s (auth disabled).", host)

        port_value = self.cfg.vllm.serve_config.get("port")
        if port_value is None:
            # Let the OS pick a port to avoid collisions among concurrent judges.
            free_port = _bind_probe(host, 0)
            if free_port is None:
                raise RuntimeError(f"Cannot bind the local judge server to {host}")
            return host, free_port
        try:
            port = int(port_value)
        except Exception as exc:
            raise ValueError("mllm_as_judge.vllm.serve_config.port must be an integer between 1 and 65535") from exc

        if port < 1 or port > 65535:
            raise ValueError("mllm_as_judge.vllm.serve_config.port must be an integer between 1 and 65535")
        # Avoid occupied ports so readiness never connects to someone else's server.
        self._release_port()
        lock = _lock_port(port) if _bind_probe(host, port) is not None else None
        if lock is None:
            free_port = _bind_probe(host, 0)
            if free_port is None:
                raise RuntimeError(f"Cannot bind the local judge server to {host}")
            logger.warning("Port %d on %s is in use; the judge server uses port %d instead", port, host, free_port)
            return host, free_port
        self._port_lock = lock
        return host, port

    def _release_port(self) -> None:
        if self._port_lock is not None and self._port_lock >= 0:
            os.close(self._port_lock)
        self._port_lock = None

    def _write_serve_config_file(self, host: str, port: int) -> Path:
        # Always set host: vLLM binds publicly otherwise. A unique alias verifies which server responds.
        serve_config = {
            key: value
            for key, value in self.cfg.vllm.serve_config.items()
            if key not in ("served-model-name", "served_model_name")
        }
        serve_config.update(
            {"host": host, "port": port, "served-model-name": [*self._configured_served_names(), self._server_alias]}
        )

        # Use a per-launch config so concurrent judges cannot overwrite it.
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="img_eval_vllm_serve_",
            suffix=".yaml",
            delete=False,
        )
        try:
            with handle:
                yaml.safe_dump(serve_config, handle, sort_keys=False, allow_unicode=False)
        except Exception as exc:
            Path(handle.name).unlink(missing_ok=True)
            raise RuntimeError(f"Failed to write local vLLM serve config: {exc}") from exc

        self._serve_config_path = Path(handle.name)
        return self._serve_config_path

    def _build_serve_command(self, serve_config_path: Path) -> list[str]:
        # Apply transformers 5.x patches inside vLLM before its model config loads.
        return [
            sys.executable,
            "-m",
            "img_eval.evaluators.mllm._vllm_compat_launcher",
            "serve",
            "--config",
            str(serve_config_path),
        ]

    @staticmethod
    def _served_model_names(payload: dict[str, Any]) -> list[str]:
        items = payload.get("data")
        if not isinstance(items, list):
            return []
        return [
            item["id"] for item in items if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
        ]

    def _wait_for_server_ready(self) -> None:
        if self._server_process is None:
            raise RuntimeError("vLLM judge server process is not running")

        models_url = f"{self._base_url}/models"
        deadline = time.monotonic() + float(self.cfg.vllm.startup_timeout_s)
        last_error = "unknown"
        started_up_at: float | None = None  # when our server logged that it serves

        while time.monotonic() < deadline:
            if self._server_process.poll() is not None:
                root_cause = self._extract_server_root_cause()
                detail = (
                    "vLLM judge server exited before readiness; "
                    f"exit_code={self._server_process.returncode}; "
                    f"server_log={self._server_log_location()}."
                )
                if root_cause is not None:
                    detail = f"{detail} Root cause: {root_cause}"
                if "Address already in use" in self._server_log_since_launch():
                    raise _PortTakenError(f"{detail}\nRecent logs:\n{self._recent_server_logs()}")
                raise RuntimeError(f"{detail}\nRecent logs:\n{self._recent_server_logs()}")

            served: list[str] | None = None
            try:
                response = requests.get(models_url, timeout=2.0)
                if response.status_code == 200:
                    served = self._served_model_names(response.json())
                else:
                    last_error = f"status={response.status_code} body={response.text[:200]!r}"
            except Exception as exc:
                last_error = str(exc)

            if served is not None and self._server_process.poll() is not None:
                continue  # our server died; whatever answered is not it (reported at the top of the loop)
            if served is not None and self._server_alias not in served:
                # Another server on the port (e.g. a judge that started at the same moment).
                last_error = f"another server answers on this port (it serves {served})"
                served = None
            if served is None:
                if started_up_at is None:
                    if "Application startup complete" in self._server_log_since_launch():
                        started_up_at = time.monotonic()
                elif time.monotonic() - started_up_at > _SERVING_GRACE_S:
                    raise _PortTakenError(
                        f"vLLM judge server started up but does not serve on port {self._port} ({last_error}); "
                        f"server_log={self._server_log_location()}"
                    )
            if served is not None:
                self._served_model_name = self._configured_served_names()[0]
                log_key_values(
                    logger,
                    "vLLM judge server ready",
                    [
                        ("endpoint", self._base_url),
                        ("served_model", self._served_model_name),
                    ],
                )
                return

            time.sleep(float(self.cfg.vllm.startup_poll_interval_s))

        root_cause = self._extract_server_root_cause()
        detail = (
            "Timed out waiting for vLLM judge server readiness. "
            f"Last probe error: {last_error}; "
            f"server_log={self._server_log_location()}."
        )
        if root_cause is not None:
            detail = f"{detail} Root cause: {root_cause}"
        raise RuntimeError(f"{detail}\nRecent logs:\n{self._recent_server_logs()}")

    def _stop_server_process(self) -> None:
        process = self._server_process
        self._server_process = None
        if process is not None:
            _terminate_process_group(process)
        self._release_port()

    def _resolve_api_key(self, api_cfg: MLLMJudgeAPIConfig) -> str | None:
        inline = api_cfg.api_key
        if isinstance(inline, str) and inline.strip():
            return inline.strip()

        value = os.getenv("OPENAI_API_KEY")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    def _register_remote_endpoint(
        self,
        *,
        client: Any,
        model: str,
        base_url: str,
        max_retries: int,
        concurrency: int,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self._async_clients.append(client)
        self._remote_endpoints.append(
            _RemoteEndpointRuntime(
                model=model,
                base_url=base_url,
                max_retries=max_retries,
                concurrency=concurrency,
                client=client,
                extra_body=extra_body,
            )
        )

    def _start_local_server(self, log_file: IO[str]) -> None:
        """Launch ``vllm serve`` on a port found free and wait until it serves the configured model."""
        bind_host, self._port = self._resolve_local_endpoint()
        host = "127.0.0.1" if bind_host in _WILDCARD_HOSTS else bind_host
        self._base_url = f"http://{host}:{self._port}/v1"
        self._served_model_name = None
        self._server_alias = f"img-eval-judge-{uuid.uuid4().hex[:12]}"
        if self._serve_config_path is not None:
            self._serve_config_path.unlink(missing_ok=True)
        serve_config_path = self._write_serve_config_file(bind_host, self._port)

        command = self._build_serve_command(serve_config_path)
        display_config_path = self.cfg._source_path or str(serve_config_path)
        log_key_values(
            logger,
            "Starting local vLLM judge server",
            [
                ("model", self._configured_local_model()),
                ("endpoint", self._base_url),
                ("config_path", display_config_path),
            ],
        )
        logger.debug("vLLM judge serve command: %s", shlex.join(command))
        log_file.flush()
        self._server_log_offset = os.path.getsize(log_file.name)
        self._server_process = subprocess.Popen(
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            # vLLM reports usage statistics to its developers unless told not to. The judge's server does not,
            # unless the user's environment sets the variable (VLLM_NO_USAGE_STATS=0 turns the reports on).
            env={"VLLM_NO_USAGE_STATS": "1", **os.environ},
        )
        _LIVE_SERVERS.add(self._server_process)
        self._wait_for_server_ready()

    def _initialize_runtime(self) -> None:
        """Initialize optional local vLLM server and AsyncOpenAI client."""

        from openai import AsyncOpenAI

        if self.cfg.backend == "local":
            # The server runs under this interpreter (_build_serve_command): what it needs is the package, importable
            # here. A `vllm` executable on PATH is not used.
            if importlib.util.find_spec("vllm") is None:
                raise RuntimeError(
                    "Local MLLM judge backend requires the `vllm` package, which this Python environment "
                    f"({sys.executable}) cannot import"
                )

            log_file = tempfile.NamedTemporaryFile(
                mode="w+",
                encoding="utf-8",
                prefix="img_eval_vllm_judge_",
                suffix=".log",
                delete=False,
            )
            self._server_log_file = log_file
            self._server_log_path = Path(log_file.name)

            try:
                for attempt in range(1, _SERVER_START_ATTEMPTS + 1):
                    try:
                        self._start_local_server(log_file)
                        break
                    except _PortTakenError:
                        if attempt == _SERVER_START_ATTEMPTS:
                            raise
                        logger.warning(
                            "Port %d was taken while the judge server started (another judge starting at the same "
                            "time?); starting it on another port",
                            self._port,
                        )
                        self._stop_server_process()
                local_client = AsyncOpenAI(
                    api_key="EMPTY",
                    base_url=self._base_url,
                    timeout=float(self.cfg.api.request_timeout),
                    max_retries=0,
                    http_client=_http_client(),
                )
                self._register_remote_endpoint(
                    client=local_client,
                    model=self._served_model_name or self._configured_local_model(),
                    base_url=self._base_url,
                    max_retries=self.cfg.api.max_retries,
                    concurrency=self.cfg.api.batch_size,
                    extra_body=self.cfg.api.extra_body,
                )
            except BaseException:  # Ctrl-C while vLLM loads too: nothing else would stop it
                self.close()
                raise
            return

        remote_pool = self.cfg.remote_api_configs()
        total_concurrency = 0
        endpoints_summary: list[str] = []
        try:
            for index, api_cfg in enumerate(remote_pool):
                if not isinstance(api_cfg.base_url, str) or not api_cfg.base_url.strip():
                    raise RuntimeError(f"mllm_as_judge.api_pool[{index}].base_url is required for backend='remote'")

                api_key = self._resolve_api_key(api_cfg)
                if not api_key:
                    raise RuntimeError(
                        "Remote judge API key is required but not configured. "
                        "Set mllm_as_judge.api.api_key / mllm_as_judge.api_pool[*].api_key or OPENAI_API_KEY. "
                        "A server without authentication (vLLM started without --api-key) accepts any value, "
                        "e.g. api_key: EMPTY."
                    )

                base_url = api_cfg.base_url.strip().rstrip("/")
                client = AsyncOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    timeout=float(api_cfg.request_timeout),
                    max_retries=0,
                    http_client=_http_client(),
                )
                concurrency = api_cfg.batch_size
                self._register_remote_endpoint(
                    client=client,
                    model=str(api_cfg.model).strip() or self.cfg.api.model,
                    base_url=base_url,
                    max_retries=api_cfg.max_retries,
                    concurrency=concurrency,
                    extra_body=api_cfg.extra_body,
                )
                total_concurrency += concurrency
                endpoints_summary.append(
                    f"{redact_url_credentials(base_url)} (model={api_cfg.model}, concurrency={concurrency})"
                )

            log_key_values(
                logger,
                "[EVALUATION] Remote judge endpoint pool",
                [
                    ("endpoints", len(self._remote_endpoints)),
                    ("total_concurrency", total_concurrency),
                    ("endpoint_details", endpoints_summary),
                ],
            )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Stop async client and optional local ``vllm serve`` process."""
        if self._async_clients:
            try:

                async def _close_all_clients(clients: list[Any]) -> None:
                    await asyncio.gather(*(client.close() for client in clients), return_exceptions=True)

                self._event_loop.run(_close_all_clients(list(self._async_clients)))
            except Exception as exc:
                logger.debug("Failed to close async OpenAI client cleanly", exc_info=exc)
            self._async_clients = []
            self._remote_endpoints = []
        self._event_loop.stop()

        self._stop_server_process()

        if self._server_log_file is not None:
            try:
                self._server_log_file.close()
            except Exception:
                pass
            self._server_log_file = None

        if self._serve_config_path is not None:
            try:
                self._serve_config_path.unlink(missing_ok=True)
            except Exception as exc:
                logger.debug("Failed to clean up local vLLM serve config file", exc_info=exc)
            self._serve_config_path = None

        self._served_model_name = None
        self._base_url = ""
        self._port = 0

    @staticmethod
    def _image_path_to_data_uri(image_path: str, jpeg_quality: int | None = None) -> str:
        """The image re-encoded as JPEG at ``jpeg_quality``; with None, the file's own bytes, as the official
        evaluation scripts send them (formats chat APIs do not take go as PNG).

        A file that does not decode is an error: sending its bytes would pass a broken image, or any readable file a
        dataset points at, to the judge.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image path does not exist: {path}")
        try:
            with Image.open(path) as img:
                img.load()
                if jpeg_quality is not None:
                    return OpenAIJudge._pil_image_to_data_uri(img, jpeg_quality)
                mime = Image.MIME.get(img.format or "", "")
                if mime not in _JUDGE_IMAGE_MIME_TYPES:
                    return OpenAIJudge._pil_image_to_data_uri(img)
        except Exception as exc:
            raise ValueError(f"Cannot decode image {path}: {exc}") from exc
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"

    @staticmethod
    def _pil_image_to_data_uri(image: Any, jpeg_quality: int | None = None) -> str:
        """JPEG at ``jpeg_quality``; with None, lossless PNG, so the judge sees the image's own pixels."""
        if not isinstance(image, Image.Image):
            raise TypeError(f"Expected PIL.Image.Image, got {type(image).__name__}")

        if jpeg_quality is not None:
            with BytesIO() as buffer:
                image.convert("RGB").save(buffer, format="JPEG", quality=jpeg_quality)
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"

        rgb = image.convert("RGB") if image.mode not in {"RGB", "RGBA", "L"} else image
        with BytesIO() as buffer:
            rgb.save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    @staticmethod
    def _as_image_data_uri(payload: Any, jpeg_quality: int | None = None) -> str | None:
        if isinstance(payload, Image.Image):
            return OpenAIJudge._pil_image_to_data_uri(payload, jpeg_quality)

        if isinstance(payload, str):
            token = payload.strip()
            if not token:
                return None
            if token.startswith(("http://", "https://", "file://", "data:")):
                return token
            return OpenAIJudge._image_path_to_data_uri(token, jpeg_quality)
        return None

    def _convert_openai_content_item(self, item: Any) -> dict[str, Any]:
        jpeg_quality = self.cfg.image_jpeg_quality
        image_data_uri = self._as_image_data_uri(item, jpeg_quality)
        if image_data_uri is not None:
            return _image_url_part(image_data_uri)

        if not isinstance(item, dict):
            return {"type": "text", "text": str(item)}

        item_type = item.get("type")
        if item_type == "text":
            return {"type": "text", "text": str(item.get("text", ""))}

        if item_type in {"image_pil", "image"}:
            payload = item.get("image")
            image_data_uri = self._as_image_data_uri(payload, jpeg_quality)
            if image_data_uri is None:
                raise ValueError("image payload is missing valid PIL image or image URL/path")
            return _image_url_part(image_data_uri, item.get("detail"))

        if item_type == "image_path":
            image_path = str(item.get("image_path", ""))
            data_uri = self._image_path_to_data_uri(image_path, jpeg_quality)
            return _image_url_part(data_uri, item.get("detail"))

        if item_type == "image_url":
            payload = item.get("image_url")
            detail = None
            if isinstance(payload, dict):
                url = str(payload.get("url", "")).strip()
                detail = payload.get("detail")
            else:
                url = str(payload).strip()
            if not url:
                raise ValueError("image_url payload is missing url")
            if url.startswith(("http://", "https://", "file://", "data:")):
                return _image_url_part(url, detail)
            return _image_url_part(self._image_path_to_data_uri(url, jpeg_quality), detail)

        return {"type": "text", "text": str(item)}

    def _convert_openai_messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for message in messages:
            role = str(message.get("role", "user"))
            content = message.get("content")

            if isinstance(content, str):
                converted.append({"role": role, "content": content})
                continue

            if not isinstance(content, list):
                converted.append({"role": role, "content": str(content)})
                continue

            converted_content = [self._convert_openai_content_item(item) for item in content]
            if len(converted_content) == 1 and converted_content[0].get("type") == "text":
                converted.append({"role": role, "content": converted_content[0]["text"]})
            else:
                converted.append({"role": role, "content": converted_content})

        return converted

    def _chat_payload(self, request: ScoringRequest, endpoint: _RemoteEndpointRuntime) -> dict[str, Any]:
        """The chat request sent for ``request``, endpoint-level extra_body (from the remote config) merged in."""
        chat_payload = self._normalize_chat_payload(request.payload, default_model=endpoint.model)
        if endpoint.extra_body:
            chat_payload["extra_body"] = {**endpoint.extra_body, **(chat_payload.get("extra_body") or {})}
        return chat_payload

    def _normalize_chat_payload(self, payload: dict[str, Any], default_model: str) -> dict[str, Any]:
        messages_raw = payload.get("messages")
        if not isinstance(messages_raw, list):
            raise ValueError("Judge request payload must include list-valued 'messages'")

        if "temperature" not in payload:
            raise ValueError("Judge request payload must include numeric 'temperature'")
        if "max_tokens" not in payload:
            raise ValueError("Judge request payload must include integer 'max_tokens'")

        temperature_raw = payload.get("temperature")
        max_tokens_raw = payload.get("max_tokens")
        if temperature_raw is None:
            raise ValueError("Judge request payload has null 'temperature'")
        if max_tokens_raw is None:
            raise ValueError("Judge request payload has null 'max_tokens'")
        temperature_value = float(temperature_raw)
        max_tokens_value = int(max_tokens_raw)
        if max_tokens_value < 1 and max_tokens_value != -1:
            raise ValueError(
                f"Judge request payload has max_tokens={max_tokens_value}; expected a positive integer, or -1 for "
                "no limit"
            )

        normalized: dict[str, Any] = {
            "model": str(payload.get("model") or default_model),
            "messages": self._convert_openai_messages(messages_raw),
            "temperature": temperature_value,
            # -1: no limit. The request leaves max_tokens out and the server decides (vLLM: the rest of the context).
            "max_tokens": None if max_tokens_value == -1 else max_tokens_value,
        }

        if payload.get("top_p") is not None:
            normalized["top_p"] = float(payload["top_p"])
        if payload.get("response_format") is not None:
            normalized["response_format"] = payload["response_format"]
        if payload.get("stop") is not None:
            normalized["stop"] = payload["stop"]
        if payload.get("extra_body") is not None:
            normalized["extra_body"] = payload["extra_body"]
        if payload.get("logprobs") is not None:
            normalized["logprobs"] = bool(payload["logprobs"])
        if payload.get("top_logprobs") is not None:
            normalized["top_logprobs"] = int(payload["top_logprobs"])

        return normalized

    @staticmethod
    def _judge_response_log_path() -> Path | None:
        raw_path = os.getenv(JUDGE_RESPONSE_LOG_ENV, "").strip()
        if not raw_path:
            return None
        return Path(raw_path)

    @staticmethod
    def _summarize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        summary: list[dict[str, Any]] = []
        for message in messages:
            content = message.get("content")
            item: dict[str, Any] = {"role": str(message.get("role", "user"))}
            if isinstance(content, str):
                item["content_type"] = "text"
                item["text_preview"] = content[:200]
            elif isinstance(content, list):
                content_types: list[str] = []
                for part in content:
                    if isinstance(part, dict):
                        content_types.append(str(part.get("type", "unknown")))
                    else:
                        content_types.append(type(part).__name__)
                item["content_type"] = "multi"
                item["part_types"] = content_types
                item["part_count"] = len(content)
            else:
                item["content_type"] = type(content).__name__
                item["content_preview"] = str(content)[:200]
            summary.append(item)
        return summary

    @staticmethod
    def _serialize_completion(completion: Any) -> Any:
        if hasattr(completion, "model_dump"):
            try:
                return completion.model_dump(mode="python")
            except Exception:
                pass
        if hasattr(completion, "model_dump_json"):
            try:
                return json.loads(completion.model_dump_json())
            except Exception:
                pass
        if isinstance(completion, dict):
            return completion
        return repr(completion)

    def _write_debug_response_record(self, record: dict[str, Any]) -> None:
        debug_path = self._judge_response_log_path()
        if debug_path is None:
            return
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        with open(debug_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False))
            fp.write("\n")

    async def _start_completion(
        self, endpoint: _RemoteEndpointRuntime, chat_payload: dict[str, Any], with_max_tokens: bool = True
    ) -> asyncio.Task[Any]:
        """Start a chat request and yield after the SDK builds it; call under the batch's send gate.

        Serializing image data can block the event loop before network I/O. The gate lets requests start
        sending between builds so idle keep-alive connections do not expire while queued.
        """
        if self._event_loop.interrupted:
            # The run is being stopped (Ctrl-C, SIGTERM): nothing is sent any more. A worker comes here when the
            # request it waited for absorbed the cancellation meant for both (_EventLoopThread._cancel_tasks).
            raise asyncio.CancelledError
        create_kwargs: dict[str, Any] = {
            "model": chat_payload["model"],
            "messages": chat_payload["messages"],
            "temperature": chat_payload["temperature"],
            "extra_body": chat_payload.get("extra_body"),
        }
        if with_max_tokens and chat_payload.get("max_tokens") is not None:
            create_kwargs["max_tokens"] = chat_payload["max_tokens"]
        # An option the request does not set is left out, not sent as null: the body is what a plain client sends.
        for option in ("top_p", "response_format", "stop", "logprobs", "top_logprobs"):
            if chat_payload.get(option) is not None:
                create_kwargs[option] = chat_payload[option]
        task = asyncio.ensure_future(endpoint.client.chat.completions.create(**create_kwargs))
        try:
            await asyncio.sleep(0)  # the task's first step: the SDK builds the request and starts sending it
        except asyncio.CancelledError:
            task.cancel()
            raise
        return task

    def _sends_max_tokens(self, endpoint: _RemoteEndpointRuntime, chat_payload: dict[str, Any]) -> bool:
        max_tokens = chat_payload.get("max_tokens")
        refused = self._max_tokens_refused.get(id(endpoint))
        return max_tokens is not None and (refused is None or max_tokens < refused)

    async def _complete(
        self,
        endpoint: _RemoteEndpointRuntime,
        chat_payload: dict[str, Any],
        pending: asyncio.Task[Any],
        sent_max_tokens: bool,
        send_gate: asyncio.Lock,
    ) -> Any:
        """Return the reply; retry without ``max_tokens`` if the server refuses the explicit limit.

        Cache only prompt-independent refusals per endpoint. Later requests at the refused limit omit it,
        while smaller limits remain explicit.
        """
        try:
            return await pending
        except Exception as exc:
            if not sent_max_tokens or not _refuses_max_tokens(exc):
                raise
            async with send_gate:
                resent = await self._start_completion(endpoint, chat_payload, with_max_tokens=False)
            completion = await resent  # Propagate refusals that persist without max_tokens.
            max_tokens = int(chat_payload["max_tokens"])
            if not _PROMPT_SIZED_REFUSAL_RE.search(str(exc)):
                refused = self._max_tokens_refused.get(id(endpoint))
                self._max_tokens_refused[id(endpoint)] = max_tokens if refused is None else min(refused, max_tokens)
            if id(endpoint) not in self._max_tokens_refusal_logged:
                self._max_tokens_refusal_logged.add(id(endpoint))
                logger.warning(
                    "The judge at %s refused max_tokens=%d (%s). Requests it refuses go again without max_tokens, so "
                    "the server's own limit bounds their replies (vLLM: what its max-model-len leaves after the "
                    "prompt); if replies are cut off, serve the judge with a longer context.",
                    endpoint.display_url,
                    max_tokens,
                    " ".join(str(exc).split())[:300],
                )
            return completion

    async def _generate_one_with_retries(
        self,
        request: ScoringRequest,
        endpoint: _RemoteEndpointRuntime,
        send_gate: asyncio.Lock,
    ) -> ScoringResponse:
        async with send_gate:
            chat_payload = self._chat_payload(request, endpoint)
            fingerprint = _request_fingerprint(chat_payload)
            sent_max_tokens = self._sends_max_tokens(endpoint, chat_payload)
            pending = await self._start_completion(endpoint, chat_payload, sent_max_tokens)
        last_error: Exception | None = None
        request_summary = {
            "model": str(chat_payload.get("model", endpoint.model)),
            "temperature": chat_payload.get("temperature"),
            "max_tokens": chat_payload.get("max_tokens"),
            "top_p": chat_payload.get("top_p"),
            "message_count": len(chat_payload["messages"]),
            "messages": self._summarize_messages(chat_payload["messages"]),
        }

        for attempt in range(1, endpoint.max_retries + 1):
            started_at = time.perf_counter()
            try:
                if attempt > 1:
                    async with send_gate:
                        sent_max_tokens = self._sends_max_tokens(endpoint, chat_payload)
                        pending = await self._start_completion(endpoint, chat_payload, sent_max_tokens)
                completion = await self._complete(endpoint, chat_payload, pending, sent_max_tokens, send_gate)
                parsed_text = _extract_completion_text(completion)
                parsed_logprobs = _extract_completion_logprobs(completion)
                self._write_debug_response_record(
                    {
                        "request_id": request.request_id,
                        "request_fingerprint": fingerprint,
                        "endpoint": endpoint.display_url,
                        "attempt": attempt,
                        "latency_ms": round((time.perf_counter() - started_at) * 1000, 2),
                        "request": request_summary,
                        "raw_completion": self._serialize_completion(completion),
                        "parsed_text": parsed_text,
                        "logprobs": parsed_logprobs,
                    }
                )
                # Retry on empty content (common under high concurrency or thinking-mode exhaustion).
                truncated = bool(completion.choices) and completion.choices[0].finish_reason == "length"
                # An empty reply cut off at max_tokens comes back the same: do not ask again.
                if not parsed_text and not truncated and attempt < endpoint.max_retries:
                    logger.warning(
                        "MLLM judge returned empty content (attempt %d/%d request_id=%s endpoint=%s); retrying",
                        attempt,
                        endpoint.max_retries,
                        request.request_id,
                        endpoint.display_url,
                    )
                    wait_s = min(2**attempt, 4) + random.uniform(0.0, 0.5)
                    await asyncio.sleep(wait_s)
                    continue
                return ScoringResponse(
                    request_id=request.request_id, text=parsed_text, logprobs=parsed_logprobs, truncated=truncated,
                )
            except Exception as exc:
                if self._event_loop.interrupted:
                    # The request was open when the run was stopped and its client closed: nothing to report or retry.
                    raise asyncio.CancelledError from None
                last_error = exc
                self._write_debug_response_record(
                    {
                        "request_id": request.request_id,
                        "endpoint": endpoint.display_url,
                        "attempt": attempt,
                        "latency_ms": round((time.perf_counter() - started_at) * 1000, 2),
                        "request": request_summary,
                        "error": str(exc),
                    }
                )
                if attempt >= endpoint.max_retries:
                    break
                wait_s = min(2**attempt, 10) + random.uniform(0.0, 0.25)
                logger.warning(
                    "MLLM judge request failed (attempt %d/%d request_id=%s endpoint=%s): %s",
                    attempt,
                    endpoint.max_retries,
                    request.request_id,
                    endpoint.display_url,
                    exc,
                )
                await asyncio.sleep(wait_s)

        error_msg = (
            f"MLLM judge request failed after {endpoint.max_retries} retries "
            f"endpoint={endpoint.display_url}: {last_error}"
        )
        logger.error("[JUDGE] %s request_id=%s", error_msg, request.request_id)
        return ScoringResponse(request_id=request.request_id, text="", error=error_msg)

    async def _generate_batch_async(
        self,
        requests_batch: list[ScoringRequest],
        progress: ProgressSink | None = None,
    ) -> list[ScoringResponse]:
        if not self._remote_endpoints:
            raise RuntimeError("Judge runtime is not started")

        worker_endpoints: list[_RemoteEndpointRuntime] = []
        for endpoint in self._remote_endpoints:
            worker_endpoints.extend([endpoint] * endpoint.concurrency)

        worker_count = min(len(worker_endpoints), len(requests_batch))
        queue: asyncio.Queue[tuple[int, ScoringRequest] | None] = asyncio.Queue()
        send_gate = asyncio.Lock()  # one request built at a time (_start_completion)

        for index, request in enumerate(requests_batch):
            queue.put_nowait((index, request))
        for _ in range(worker_count):
            queue.put_nowait(None)

        ordered_responses: list[ScoringResponse | None] = [None] * len(requests_batch)

        async def _worker(endpoint: _RemoteEndpointRuntime) -> None:
            while True:
                item = await queue.get()
                try:
                    if item is None:
                        return

                    index, request = item
                    response = await self._generate_one_with_retries(request, endpoint=endpoint, send_gate=send_gate)
                    ordered_responses[index] = response
                    if progress is not None:
                        progress.update()
                except Exception as exc:
                    index, request = item  # type: ignore[misc]
                    ordered_responses[index] = ScoringResponse(
                        request_id=request.request_id, text="", error=f"Unexpected judge error: {exc}",
                    )
                    if progress is not None:
                        progress.update()
                finally:
                    queue.task_done()

        workers = [asyncio.create_task(_worker(worker_endpoints[idx])) for idx in range(worker_count)]
        await queue.join()
        await asyncio.gather(*workers)

        responses: list[ScoringResponse] = []
        for index, response in enumerate(ordered_responses):
            if response is None:
                raise RuntimeError(f"MLLM judge batch response missing index={index}")
            responses.append(response)

        error_count = sum(1 for r in responses if r.error is not None)
        if error_count > 0:
            logger.warning("[JUDGE] Batch completed with %d/%d error-marked responses", error_count, len(responses))

        return responses

    def _pre_encode_payload_images(self, requests: list[ScoringRequest]) -> None:
        """Encode each distinct image once in threads before sending the async batch.

        Shared data URIs prevent duplicate work and leave the event loop available for I/O.
        """
        slots: dict[Any, tuple[Any, list[tuple[list[Any], int]]]] = {}
        for request in requests:
            messages = request.payload.get("messages")
            if not isinstance(messages, list):
                continue
            for message in messages:
                content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(content, list):
                    continue
                for idx, item in enumerate(content):
                    if not isinstance(item, dict):
                        continue
                    item_type = item.get("type")
                    source: Any = None
                    key: Any = None
                    if item_type in ("image_pil", "image") and isinstance(item.get("image"), Image.Image):
                        source = item["image"]
                        key = ("pil", id(source))
                    elif item_type == "image_path" and str(item.get("image_path", "")).strip():
                        source = str(item["image_path"]).strip()
                        key = ("path", source)
                    if key is not None:
                        slots.setdefault(key, (source, []))[1].append((content, idx))
        if not slots:
            return

        def encode(key: Any) -> None:
            source, positions = slots.pop(key)
            try:
                if isinstance(source, str):
                    data_uri = self._image_path_to_data_uri(source, self.cfg.image_jpeg_quality)
                else:
                    data_uri = self._pil_image_to_data_uri(source, self.cfg.image_jpeg_quality)
            except Exception as exc:
                # Leave failed encodings unchanged; only requests using that image fail on send.
                logger.debug("Could not pre-encode image %s: %s", key, exc)
                return
            # Release decoded images once their payloads are encoded.
            for content, idx in positions:
                content[idx] = _image_url_part(data_uri, content[idx].get("detail"))

        keys = list(slots)
        with ThreadPoolExecutor(max_workers=min(64, len(keys))) as pool:
            list(pool.map(encode, keys))

    @staticmethod
    def _load_cached_responses() -> dict[str, _LoggedReply]:
        """Load the last successful reply per request ID from judge_responses.jsonl.

        Logs persist across runs with ``overwrite_responses=false``. Ignore records without a request
        fingerprint; their inputs cannot be verified.
        """
        log_path = OpenAIJudge._judge_response_log_path()
        if log_path is None or not log_path.exists():
            return {}
        cache: dict[str, _LoggedReply] = {}
        try:
            with open(log_path, encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    rid = record.get("request_id")
                    parsed = record.get("parsed_text")
                    fingerprint = record.get("request_fingerprint")
                    if rid and parsed is not None and fingerprint and "error" not in record:
                        cache[rid] = _LoggedReply(
                            str(fingerprint), str(parsed), record.get("logprobs"), _logged_reply_truncated(record)
                        )
        except Exception as exc:
            logger.warning("Failed to load cached judge responses: %s", exc)
            return {}
        return cache

    def _reusable_reply(self, request: ScoringRequest, logged: _LoggedReply | None) -> ScoringResponse | None:
        """Reuse a fingerprint-matched reply unless this run already answered the ID; parse retries need a new reply."""
        if logged is None or request.request_id in self._answered:
            return None
        if request.payload.get("logprobs") and logged.logprobs is None:
            return None
        try:
            fingerprint = _request_fingerprint(self._chat_payload(request, self._remote_endpoints[0]))
        except Exception:
            return None
        if fingerprint != logged.fingerprint:
            return None
        return ScoringResponse(
            request_id=request.request_id, text=logged.text, logprobs=logged.logprobs, truncated=logged.truncated
        )

    def generate_batch(
        self,
        requests: list[ScoringRequest],
        progress: ProgressSink | None = None,
    ) -> list[ScoringResponse]:
        if not requests:
            return []
        if not self._remote_endpoints:
            raise RuntimeError("Judge runtime is not started")

        # Pre-encode images in threads before cache lookup; the fingerprint must include their bytes.
        self._pre_encode_payload_images(requests)

        # Reuse matching replies when response logging persists across runs.
        cached = self._load_cached_responses()
        pending_requests: list[ScoringRequest] = []
        cached_indices: dict[int, ScoringResponse] = {}
        for idx, req in enumerate(requests):
            reused = self._reusable_reply(req, cached.get(req.request_id)) if cached else None
            if reused is not None:
                cached_indices[idx] = reused
            else:
                pending_requests.append(req)
        if cached_indices:
            logger.info(
                "[JUDGE] Resuming: %d cached, %d pending out of %d total requests",
                len(cached_indices),
                len(pending_requests),
                len(requests),
            )
            if progress is not None:
                for _ in cached_indices:
                    progress.update()
        self._answered.update(req.request_id for req in requests)

        try:
            if pending_requests:
                new_responses = self._event_loop.run(self._generate_batch_async(pending_requests, progress=progress))
            else:
                new_responses = []
        except Exception as exc:
            raise RuntimeError(f"MLLM judge batch generation failed: {exc}") from exc

        # Merge cached and new responses in original order.
        if not cached_indices:
            return new_responses

        new_iter = iter(new_responses)
        merged: list[ScoringResponse] = []
        for idx in range(len(requests)):
            if idx in cached_indices:
                merged.append(cached_indices[idx])
            else:
                merged.append(next(new_iter))
        return merged
