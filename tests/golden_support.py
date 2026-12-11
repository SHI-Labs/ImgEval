"""Shared test harness: repository paths, a fake OpenAI-compatible chat server and the golden runs' fake judge on
top of it, a launch-file writer, the CLI runner, and run-bundle snapshots."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TypeVar

import pytest
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs"  # where the shipped evaluator configs (configs/eval/) are looked up
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
BENCHMARKS = "golden_t2i, golden_edit, golden_multiturn"

# Opt-in tests over the built-in benchmarks' real datasets (pytest -m benchmark_data): the local HF cache that
# holds them, and the marks of a module of such tests.
DATASET_DIR = os.environ.get("IMG_EVAL_TEST_DATASET_DIR", "")
NEEDS_BENCHMARK_DATA = [
    pytest.mark.benchmark_data,
    pytest.mark.skipif(not DATASET_DIR, reason="set IMG_EVAL_TEST_DATASET_DIR to the benchmark dataset cache"),
]

_Chat = TypeVar("_Chat", bound="ChatServer")


@dataclass(frozen=True)
class ChatReply:
    """One answer of the fake chat server.

    With ``status`` 200 it is a completion: ``content``, ``finish_reason``, and when given ``logprobs`` (the entries
    of ``choices[0].logprobs.content``, see ``token_logprobs``) and ``reasoning_content``. Any other ``status`` is an
    HTTP error whose JSON body is ``{"error": error}``; without ``error`` the reply has no body.
    """

    content: str | None = ""
    finish_reason: str = "stop"
    logprobs: list[dict[str, Any]] | None = None
    reasoning_content: str | None = None
    status: int = 200
    error: dict[str, Any] | None = None


@dataclass(frozen=True)
class ChatRequest:
    """A request the fake chat server received: its JSON body, the bytes it came as, its headers (names in lower
    case) and the client's port (one per connection)."""

    body: dict[str, Any]
    raw: bytes
    headers: dict[str, str]
    client_port: int


def token_logprobs(candidates: Sequence[tuple[str, float]], token: str | None = None) -> dict[str, Any]:
    """The logprobs entry of one generated token. ``candidates`` are (token, probability) pairs in the order the
    server lists them as ``top_logprobs``; the generated token is ``token``, the first candidate by default."""
    top = [{"token": name, "logprob": math.log(probability), "bytes": None} for name, probability in candidates]
    generated = top[0] if token is None else next(entry for entry in top if entry["token"] == token)
    return {**generated, "top_logprobs": top}


def image_bytes(part: dict[str, Any]) -> bytes:
    """The bytes of an image part (``{"type": "image_url", ...}``) of a request the fake chat server received."""
    return base64.b64decode(part["image_url"]["url"].split(",", 1)[1])


class ChatServer:
    """A fake OpenAI-compatible server (a judge, a reward model's server) on a free localhost port.

    ``reply(body)`` answers each ``POST .../chat/completions``: a string is the reply's text, an ``int`` an HTTP
    status without a body, a ``ChatReply`` anything else. It is called for one request at a time, so it may count.
    Every request is recorded in ``requests``. With ``models``, ``GET .../models`` lists them, as vLLM does.
    """

    def __init__(self, reply: Callable[[dict[str, Any]], str | int | ChatReply], models: Sequence[str] | None = None):
        self.url = ""  # http://127.0.0.1:<port>/v1, set when the server starts
        self.port = 0
        self.models = models
        self.requests: list[ChatRequest] = []
        self._reply = reply
        self._lock = threading.Lock()

    @property
    def bodies(self) -> list[dict[str, Any]]:
        """The JSON bodies of the requests received so far, in the order they arrived."""
        return [request.body for request in self.requests]

    def answer(self, request: ChatRequest) -> ChatReply:
        """Record ``request`` and return the reply to it (called by the HTTP handler)."""
        with self._lock:
            self.requests.append(request)
            reply = self._reply(request.body)
        if isinstance(reply, ChatReply):
            return reply
        return ChatReply(status=reply) if isinstance(reply, int) else ChatReply(content=reply)

    def api(
        self, model: str = "fake-judge", *, batch_size: int = 4, max_retries: int = 1, request_timeout: int = 30
    ) -> dict[str, Any]:
        """The settings of this server as an endpoint: an ``api_pool`` entry of a judge config, or the ``api`` of a
        reward model's OpenAI backend."""
        return {
            "model": model,
            "base_url": self.url,
            "api_key": "EMPTY",
            "batch_size": batch_size,
            "max_retries": max_retries,
            "request_timeout": request_timeout,
        }

    def write_judge_config(
        self, path: Path, *, batch_size: int = 4, max_retries: int = 1, request_timeout: int = 30, **settings: Any
    ) -> Path:
        """Write a remote judge config with this server as its one endpoint. ``settings`` are the config's other
        top-level keys, e.g. ``image_jpeg_quality=None`` or ``parse_retry_max_rounds=0``."""
        endpoint = self.api(batch_size=batch_size, max_retries=max_retries, request_timeout=request_timeout)
        config = {"backend": "remote", **settings, "api_pool": [endpoint]}
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return path

    def write_api_config(self, path: Path, model: str) -> Path:
        """Write the config a reward profile's ``config_path`` names: this server as a remote OpenAI backend."""
        config = {"backend": "remote", "api": self.api(model)}
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return path


class _ChatHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        headers = {name.lower(): value for name, value in self.headers.items()}
        request = ChatRequest(json.loads(raw), raw, headers, self.client_address[1])
        reply = self.server.chat.answer(request)  # type: ignore[attr-defined]
        if reply.status != 200:
            self._send(reply.status, None if reply.error is None else {"error": reply.error})
            return
        message: dict[str, Any] = {"role": "assistant", "content": reply.content}
        if reply.reasoning_content is not None:
            message["reasoning_content"] = reply.reasoning_content
        choice: dict[str, Any] = {"index": 0, "message": message, "finish_reason": reply.finish_reason}
        if reply.logprobs is not None:
            choice["logprobs"] = {"content": reply.logprobs}
        completion = {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": 0,
            "model": request.body.get("model"),
            "choices": [choice],
        }
        self._send(200, completion)

    def do_GET(self) -> None:
        models = self.server.chat.models  # type: ignore[attr-defined]
        if models is None:
            self.send_error(HTTPStatus.NOT_IMPLEMENTED, f"Unsupported method ({self.command!r})")
            return
        self._send(200, {"object": "list", "data": [{"id": name, "object": "model"} for name in models]})

    def _send(self, status: int, payload: dict[str, Any] | None) -> None:
        data = b"" if payload is None else json.dumps(payload).encode("utf-8")
        self.send_response(status)
        if payload is not None:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def _serve(chat: _Chat, keep_alive: bool, idle_timeout: float | None) -> Iterator[_Chat]:
    # keep_alive: HTTP/1.1, connections stay open and are pooled by the client, as with vLLM and hosted APIs.
    # idle_timeout: the server closes a connection that sent no request for that many seconds, like uvicorn.
    settings = {"protocol_version": "HTTP/1.1" if keep_alive else "HTTP/1.0", "timeout": idle_timeout}
    server = ThreadingHTTPServer(("127.0.0.1", 0), type("_Handler", (_ChatHandler,), settings))
    server.chat = chat  # type: ignore[attr-defined]
    chat.port = int(server.server_address[1])
    chat.url = f"http://127.0.0.1:{chat.port}/v1"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield chat
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def chat_server(
    reply: Callable[[dict[str, Any]], str | int | ChatReply],
    *,
    models: Sequence[str] | None = None,
    keep_alive: bool = False,
    idle_timeout: float | None = None,
) -> Iterator[ChatServer]:
    """Serve ``reply`` as a fake chat server on a free localhost port (see ``ChatServer``)."""
    yield from _serve(ChatServer(reply, models), keep_alive, idle_timeout)


def _text_and_images(body: dict[str, Any]) -> tuple[str, int]:
    texts: list[str] = []
    images = 0
    for message in body["messages"]:
        content = message["content"]
        parts = content if isinstance(content, list) else [{"type": "text", "text": str(content)}]
        for part in parts:
            if part.get("type") == "text":
                texts.append(part["text"])
            elif part.get("type") == "image_url":
                images += 1
    return "\n".join(texts), images


class FakeJudge(ChatServer):
    """The judge of the golden runs: a 1-5 score that depends only on the request's text parts."""

    def __init__(self) -> None:
        super().__init__(self._score)

    @staticmethod
    def _score(body: dict[str, Any]) -> ChatReply:
        text, _ = _text_and_images(body)
        score = 1 + int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % 5
        logprobs = None
        if body.get("logprobs"):
            # GenEval2 scores the first token's top logprobs: "Yes" with probability 0.1-0.9, from the same text hash.
            p_yes = (score - 0.5) / 5
            logprobs = [token_logprobs([("Yes", p_yes), ("No", 1 - p_yes)], token="Yes" if p_yes >= 0.5 else "No")]
        return ChatReply(content=f"<think>checked</think> {score}", logprobs=logprobs)

    def request_snapshot(self) -> list[dict[str, Any]]:
        """What each received request sent the judge (text hash and preview, image count, sampling settings), in a
        stable order (the client sends them concurrently), so tests can pin it."""
        snapshot = []
        for body in self.bodies:
            text, images = _text_and_images(body)
            snapshot.append(
                {
                    "model": body.get("model"),
                    "temperature": body.get("temperature"),
                    "max_tokens": body.get("max_tokens"),
                    "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                    "text_head": text[:80],
                    "images": images,
                }
            )
        return sorted(snapshot, key=lambda request: json.dumps(request, sort_keys=True))

    def write_config(self, path: Path, batch_size: int = 8) -> Path:
        return self.write_judge_config(path, batch_size=batch_size, request_timeout=60)


@contextmanager
def fake_judge_server() -> Iterator[FakeJudge]:
    """Serve the golden runs' fake judge on a free localhost port."""
    yield from _serve(FakeJudge(), keep_alive=False, idle_timeout=None)


def builtin_benchmarks() -> list[str]:
    """The names of the benchmarks that ship with img_eval; the golden_* fixtures, when the benchmark search path
    holds them, are left out."""
    from img_eval.benchmarks.manager import list_benchmarks

    names = [name for name in list_benchmarks() if not name.startswith("golden_")]
    assert len(names) >= 15, names
    return names


def gradient_image(size: tuple[int, int], mode: str = "RGB") -> Image.Image:
    """A test image without flat areas (three gradients as its channels, a fourth as alpha for ``RGBA``)."""
    channels = [
        Image.linear_gradient("L").resize(size),
        Image.radial_gradient("L").resize(size),
        Image.linear_gradient("L").rotate(90).resize(size),
    ]
    image = Image.merge("RGB", channels)
    if mode == "RGBA":
        image.putalpha(Image.linear_gradient("L").rotate(45).resize(size))
    return image


def write_hub_cache_entry(
    cache: Path, dataset_id: str, commit: str, prompts: list[str], modified: int = 0
) -> Path:
    """What `datasets` leaves in its cache after loading the split "test" of a Hub dataset at ``commit``: rows with
    a ``prompt``, in the directory named after the commit. ``modified`` orders the entries in time: when the Hub
    cannot serve a revision, the library loads the most recently modified entry."""
    from datasets import Dataset, DatasetInfo, Features, SplitInfo, Value
    from datasets.arrow_writer import ArrowWriter
    from datasets.splits import SplitDict

    namespace, name = dataset_id.split("/")
    directory = cache / f"{namespace}___{name}" / "default" / "0.0.0" / commit
    directory.mkdir(parents=True)
    features = Features({"prompt": Value("string")})
    with ArrowWriter(features=features, path=str(directory / f"{name}-test.arrow")) as writer:
        writer.write_table(Dataset.from_dict({"prompt": prompts}, features=features).data.table)
        num_examples, num_bytes = writer.finalize()
    splits = SplitDict(dataset_name=name)
    splits.add(SplitInfo(name="test", num_bytes=num_bytes, num_examples=num_examples))
    info = DatasetInfo(features=features, builder_name="parquet", dataset_name=name, config_name="default",
                       version="0.0.0", splits=splits)
    info.write_to_directory(str(directory))
    os.utime(directory, (1_700_000_000 + modified, 1_700_000_000 + modified))
    return directory


def write_launch(
    tmp_path: Path,
    evaluator_lines: list[str],
    benchmarks: str = BENCHMARKS,
    *,
    images_per_prompt: int = 2,
    dataset_dir: Path | None = None,
    dataset_limit: int = -1,
    model_path: str = "none",
) -> Path:
    launch = tmp_path / "launch.yaml"
    launch.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: dummy",
                f"  model_path: {model_path}",
                "  batch_size: 2",
                f"  images_per_prompt: {images_per_prompt}",
                "  overwrite_existing: false",
                "general:",
                "  num_gpu: 1",
                *([] if evaluator_lines else ["  skip_evaluation: true"]),
                f"  output_dir: {tmp_path / 'out'}",
                f"  dataset_dir: {dataset_dir or tmp_path / 'datasets'}",
                "evaluation:",
                f"  benchmark: {benchmarks}",
                f"  dataset_limit: {dataset_limit}",
                *(["  evaluator_config:", *evaluator_lines] if evaluator_lines else []),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return launch


def run_cli(
    launch: Path,
    extra_env: dict[str, str] | None = None,
    timeout: int = 600,
    expect_success: bool = True,
    cwd: Path = REPO_ROOT,
) -> subprocess.CompletedProcess[str]:
    """Run ``python -m img_eval.cli launch`` like a user would; ``extra_env`` overrides the defaults below."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_INTERNAL_")}
    env.update(
        {
            "IMG_EVAL_BENCHMARK_PATHS": str(GOLDEN_DIR / "benchmarks"),
            "CUDA_VISIBLE_DEVICES": "",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
        }
    )
    env.update(extra_env or {})
    proc = subprocess.run(
        [sys.executable, "-m", "img_eval.cli", str(launch)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if expect_success:
        assert proc.returncode == 0, f"img_eval exited {proc.returncode}:\n{proc.stderr[-4000:]}"
    return proc


def normalize(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, str):
        for old, new in replacements.items():
            value = value.replace(old, new)
        return value
    if isinstance(value, list):
        return [normalize(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: normalize(item, replacements) for key, item in value.items()}
    return value


def snapshot_bundles(tmp_path: Path, dataset_dir: Path | None = None) -> dict[str, Any]:
    replacements = {str(tmp_path): "<tmp>", str(REPO_ROOT): "<repo>"}
    if dataset_dir is not None:
        replacements = {str(dataset_dir): "<datasets>", **replacements}
    runs = tmp_path / "out" / "runs"
    files = sorted(path for path in runs.rglob("*") if path.is_file())
    snapshot: dict[str, Any] = {"files": [path.relative_to(runs).as_posix() for path in files]}
    for path in files:
        rel = path.relative_to(runs).as_posix()
        if path.suffix == ".png":
            with Image.open(path) as image:
                pixels = image.convert("RGB").tobytes()
                snapshot[rel] = {"size": list(image.size), "pixels": hashlib.sha256(pixels).hexdigest()[:16]}
        elif path.name == "summary.json":
            snapshot[rel] = normalize(json.loads(path.read_text(encoding="utf-8")), replacements)
        elif path.name == "results.jsonl":
            lines = path.read_text(encoding="utf-8").splitlines()
            snapshot[rel] = [normalize(json.loads(line), replacements) for line in lines if line.strip()]
        elif path.name == "run_manifest.json":
            snapshot[rel] = sorted(json.loads(path.read_text(encoding="utf-8")))
    return snapshot


def assert_matches_golden(name: str, snapshot: Any) -> None:
    """Compare ``snapshot``, as JSON, with tests/golden/expected/<name>.json (IMG_EVAL_UPDATE_GOLDEN=1 rewrites it)."""
    expected_path = GOLDEN_DIR / "expected" / f"{name}.json"
    if os.environ.get("IMG_EVAL_UPDATE_GOLDEN") == "1":
        expected_path.write_text(json.dumps(snapshot, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    assert json.loads(json.dumps(snapshot)) == expected, f"{name} differs from {expected_path.relative_to(REPO_ROOT)}"
