"""`gemini` adapter against a local server that speaks the Gemini API's `generateContent`.

The replies are those of the real API: an inline image; `finishReason: NO_IMAGE` with empty content for a prompt the
model declines; a blocked prompt; errors with `{"error": {"code", "message", "status"}}`.
"""

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from img_eval.config import load_launch_config
from img_eval.inference.base import Instance, Refusal
from img_eval.inference.factory import build_t2i_model
from img_eval.models.gemini import GeminiModel
from img_eval.runtime_types import ConditioningImage
from tests.golden_support import REPO_ROOT, run_cli

RED = (200, 10, 10)
KEY = "secret-key-from-the-environment"


def _png(color: tuple[int, int, int]) -> str:
    buf = BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class _GeminiHandler(BaseHTTPRequestHandler):
    """A word in the prompt selects the reply."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["contents"][0]["parts"][0]["text"]
        requests = self.server.requests  # type: ignore[attr-defined]
        requests.append({"path": self.path, "key": self.headers["x-goog-api-key"], "body": body})
        if "overloaded" in prompt:
            return self._error(503, "The model is overloaded.", "UNAVAILABLE")
        if "quota once" in prompt and sum("quota once" in json.dumps(r["body"]) for r in requests) == 1:
            return self._error(429, "Quota exceeded.", "RESOURCE_EXHAUSTED")
        if "declined" in prompt:
            return self._send({"candidates": [{"content": {}, "finishReason": "NO_IMAGE", "index": 0}]})
        if "unsafe image" in prompt:
            candidate = {"content": {}, "finishReason": "IMAGE_SAFETY", "finishMessage": "The image was filtered."}
            return self._send({"candidates": [candidate]})
        if "blocked" in prompt:
            return self._send({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}})
        if "in words" in prompt:
            parts = [{"text": "Here is a description instead."}]
            return self._send({"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}]})
        parts = [{"inlineData": {"mimeType": "image/png", "data": _png(RED)}}]
        self._send({"candidates": [{"content": {"parts": parts, "role": "model"}, "finishReason": "STOP", "index": 0}]})

    def _error(self, code: int, message: str, status: str) -> None:
        self._send({"error": {"code": code, "message": message, "status": status}}, code)

    def _send(self, reply: dict[str, Any], status: int = 200) -> None:
        payload = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def gemini_server() -> Iterator[ThreadingHTTPServer]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _GeminiHandler)
    server.requests = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def _url(server: ThreadingHTTPServer) -> str:
    return f"http://127.0.0.1:{server.server_address[1]}/v1beta"


def _model(server: ThreadingHTTPServer, **kwargs: Any) -> GeminiModel:
    settings = {"api_key": KEY, "max_retries": 2, "retry_delay": 0.0, "max_concurrent_requests": 1, **kwargs}
    return GeminiModel("gemini", "gemini-test-image", base_url=_url(server), **settings)


def _prompts(server: ThreadingHTTPServer) -> list[str]:
    return [request["body"]["contents"][0]["parts"][0]["text"] for request in server.requests]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("config", "api_model"),
    [("nano_banana", "gemini-2.5-flash-image"), ("nano_banana_2", "gemini-3.1-flash-image")],
)
def test_gemini_image_configs_ask_the_gemini_api_for_a_square_image(
    gemini_server: ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch, config: str, api_model: str
) -> None:
    """The key is not in the file: it comes from the environment and travels in a header."""
    run = load_launch_config(REPO_ROOT / "configs" / "models" / f"{config}.yaml").runs[0]
    assert (run.adapter or run.model_name, run.model_path) == ("gemini", api_model)
    assert "api_key" not in run.adapter_kwargs

    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    local = {**run.adapter_kwargs, "base_url": _url(gemini_server)}
    model = build_t2i_model(run.model_copy(update={"adapter_kwargs": local}))
    (image,) = model.generate([Instance(arguments=("a red cube",))])

    (request,) = gemini_server.requests  # type: ignore[attr-defined]
    assert request["path"] == f"/v1beta/models/{api_model}:generateContent" and request["key"] == KEY
    assert request["body"] == {
        "contents": [{"parts": [{"text": "a red cube"}]}],
        "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": "1:1"}},
    }
    assert image.mode == "RGB" and image.getpixel((0, 0)) == RED


def test_what_the_api_marks_as_declined_is_a_refusal_and_not_asked_again(gemini_server: ThreadingHTTPServer) -> None:
    model = _model(gemini_server, image_size="2K")
    prompts = ["a red cube", "something declined", "an unsafe image", "something blocked"]
    image, declined, unsafe, blocked = model.generate([Instance(arguments=(prompt,)) for prompt in prompts])

    assert image.getpixel((0, 0)) == RED
    assert declined == Refusal("NO_IMAGE")
    assert unsafe == Refusal("IMAGE_SAFETY: The image was filtered.")
    assert blocked == Refusal("prompt blocked: PROHIBITED_CONTENT")
    assert _prompts(gemini_server) == prompts  # each asked once
    config = gemini_server.requests[0]["body"]["generationConfig"]  # type: ignore[attr-defined]
    assert config == {"responseModalities": ["IMAGE"], "imageConfig": {"imageSize": "2K"}}


def test_a_failing_request_is_retried_and_then_stops_the_run(
    gemini_server: ThreadingHTTPServer, caplog: pytest.LogCaptureFixture
) -> None:
    """Quota and server errors, and a reply that has neither an image nor a refusal, are failures."""
    model = _model(gemini_server)
    (image,) = model.generate([Instance(arguments=("quota once",))])
    assert image.getpixel((0, 0)) == RED and _prompts(gemini_server) == ["quota once"] * 2
    assert "HTTP 429 from the Gemini API (RESOURCE_EXHAUSTED: Quota exceeded.)" in caplog.text

    for prompt in ("overloaded", "answered in words"):
        with pytest.raises(RuntimeError, match=f"All 2 attempts failed for: {prompt}") as failure:
            model.generate([Instance(arguments=(prompt,))])
        assert KEY not in str(failure.value) and KEY not in str(failure.value.__cause__)
    assert "HTTP 503 from the Gemini API (UNAVAILABLE: The model is overloaded.)" in caplog.text
    assert "returned no image and no refusal (finishReason='STOP')" in caplog.text
    assert _prompts(gemini_server)[2:] == ["overloaded"] * 2 + ["answered in words"] * 2
    assert KEY not in caplog.text


def test_edit_requests_are_rejected(gemini_server: ThreadingHTTPServer) -> None:
    model = _model(gemini_server)
    assert model.generate([]) == []
    source = ConditioningImage(role="source", image=Image.new("RGB", (8, 8)))
    with pytest.raises(ValueError, match="does not support image editing"):
        model.generate([Instance(arguments=("make it red",), conditioning_images=(source,))])
    assert gemini_server.requests == []  # type: ignore[attr-defined]


def _launch(tmp_path: Path, base_url: str, **generation: Any) -> Path:
    lines = [
        "generation:",
        "  model_name: gemini",
        "  model_path: gemini-test-image",
        f"  base_url: {base_url}",
        "  overwrite_existing: false",
        *(f"  {key}: {value}" for key, value in generation.items()),
        "general:",
        f"  output_dir: {tmp_path / 'out'}",
        f"  dataset_dir: {tmp_path / 'datasets'}",
        "  skip_evaluation: true",
        "evaluation:",
        "  benchmark: golden_t2i",
    ]
    launch = tmp_path / "launch.yaml"
    launch.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return launch


def test_a_resumed_run_with_other_transport_settings_asks_for_no_image_again(
    gemini_server: ThreadingHTTPServer, tmp_path: Path
) -> None:
    """Timeout, retries and concurrency carry the requests and are not generation settings; the endpoint is one."""
    env = {"GEMINI_API_KEY": KEY}
    url = _url(gemini_server)
    run_cli(_launch(tmp_path, url, max_concurrent_requests=8), env)
    assert len(gemini_server.requests) == 4  # type: ignore[attr-defined]

    other_transport = {"max_concurrent_requests": 2, "timeout": 30, "max_retries": 2, "retry_delay": 1.0}
    proc = run_cli(_launch(tmp_path, url, **other_transport), env)
    assert "All images already exist; skipping model startup" in proc.stderr
    assert len(gemini_server.requests) == 4  # type: ignore[attr-defined]

    # Another endpoint can be another model: its images replace these.
    proc = run_cli(_launch(tmp_path, url.replace("/v1beta", "/mirror/v1beta"), **other_transport), env)
    assert "4 existing images" in proc.stderr and "were generated with other settings" in proc.stderr
    assert len(gemini_server.requests) == 8  # type: ignore[attr-defined]
    assert KEY not in proc.stderr and KEY not in proc.stdout
