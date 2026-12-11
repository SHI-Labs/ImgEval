"""`openai_compatible` adapter through the real openai SDK, against a local OpenAI-compatible images server."""

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from typing import Any

import pytest
from PIL import Image

from img_eval.inference.base import Instance, Refusal
from img_eval.models.openai import OpenAICompatibleModel
from img_eval.runtime_types import ConditioningImage

RED = (200, 10, 10)


def _png(color: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return buf.getvalue()


class _ImagesHandler(BaseHTTPRequestHandler):
    """Replies with base64 like GPT image models, or with a URL when the request asks for one.

    A word in the prompt selects another reply: a refusal as OpenAI words it (HTTP 400 with a safety error code), as
    Google's OpenAI-compatible endpoint does (HTTP 200 without an image), or a failure.
    """

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        requests = self.server.requests  # type: ignore[attr-defined]
        requests.append(
            {
                "path": self.path, "content_type": self.headers["Content-Type"],
                "authorization": self.headers["Authorization"], "body": body,
            }
        )
        if b"moderated" in body:
            return self._error(400, "moderation_blocked", "Your request was rejected by the safety system.")
        if b"against policy" in body:
            return self._error(400, "content_policy_violation", "Your request was rejected by the safety system.")
        if b"wrong size" in body:
            return self._error(400, "invalid_value", "Invalid value: '7x7'.")
        if b"overloaded" in body:
            return self._error(503, None, "The server is overloaded.")
        if b"rate limited once" in body and sum(b"rate limited once" in r["body"] for r in requests) == 1:
            return self._error(429, "rate_limit_exceeded", "Rate limit reached.")
        if b"declined" in body:
            return self._send(json.dumps({"model": "an-image-model"}).encode(), "application/json")
        if b'"response_format": "url"' in body or b'"response_format":"url"' in body:
            item = {"url": f"http://127.0.0.1:{self.server.server_address[1]}/image.png"}
        else:
            item = {"b64_json": base64.b64encode(_png(RED)).decode()}
        self._send(json.dumps({"created": 0, "data": [item]}).encode(), "application/json")

    def _error(self, status: int, code: str | None, message: str) -> None:
        error = {"message": message, "type": "invalid_request_error", "param": None, "code": code}
        self._send(json.dumps({"error": error}).encode(), "application/json", status)

    def do_GET(self) -> None:
        self._send(_png(RED), "image/png")

    def _send(self, payload: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def images_server() -> Iterator[ThreadingHTTPServer]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ImagesHandler)
    server.requests = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def _model(server: ThreadingHTTPServer, **kwargs: Any) -> OpenAICompatibleModel:
    return OpenAICompatibleModel(
        model_name="gpt_image_1",
        model_path="gpt-image-1",
        base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
        api_key="sk-test",
        **{"max_retries": 1, **kwargs},
    )


def test_gpt_image_requests_carry_no_response_format(images_server: ThreadingHTTPServer) -> None:
    """GPT image models reject `response_format` and an edit upload without an image MIME type."""
    model = _model(images_server)
    source = ConditioningImage(role="source", image=Image.new("RGB", (8, 8), (0, 0, 255)))
    (generated,) = model.generate([Instance(arguments=("a red cube",))])
    (edited,) = model.generate([Instance(arguments=("make it red",), conditioning_images=(source,))])

    generate_request, edit_request = images_server.requests  # type: ignore[attr-defined]
    assert generate_request["path"] == "/v1/images/generations"
    assert json.loads(generate_request["body"]) == {"model": "gpt-image-1", "prompt": "a red cube", "n": 1}
    assert edit_request["path"] == "/v1/images/edits"
    assert edit_request["content_type"].startswith("multipart/form-data")
    assert b'name="response_format"' not in edit_request["body"]
    assert b'filename="source.png"\r\nContent-Type: image/png' in edit_request["body"]
    for image in (generated, edited):
        assert image.size == (8, 8) and image.getpixel((0, 0)) == RED


def test_response_format_is_sent_when_set_and_url_replies_are_fetched(images_server: ThreadingHTTPServer) -> None:
    (image,) = _model(images_server, response_format="url").generate([Instance(arguments=("a red cube",))])

    (request,) = images_server.requests  # type: ignore[attr-defined]
    assert json.loads(request["body"])["response_format"] == "url"
    assert image.getpixel((0, 0)) == RED


def _prompts(server: ThreadingHTTPServer) -> list[str]:
    return [json.loads(request["body"])["prompt"] for request in server.requests]  # type: ignore[attr-defined]


def test_a_refused_prompt_is_returned_as_a_refusal_and_not_asked_again(images_server: ThreadingHTTPServer) -> None:
    """What the provider marks as refused: OpenAI's safety error codes, and a reply without an image or an error."""
    model = _model(images_server, max_retries=3, retry_delay=0.0, max_concurrent_requests=1)
    prompts = ["a red cube", "something moderated", "something against policy", "something declined"]
    image, moderated, policy, declined = model.generate([Instance(arguments=(prompt,)) for prompt in prompts])

    assert image.getpixel((0, 0)) == RED
    assert moderated == Refusal("moderation_blocked: Your request was rejected by the safety system.")
    assert policy == Refusal("content_policy_violation: Your request was rejected by the safety system.")
    assert declined == Refusal("the API answered without an image and without an error")
    assert _prompts(images_server) == prompts  # each asked once


def test_a_failing_request_is_retried_and_then_stops_the_run(images_server: ThreadingHTTPServer) -> None:
    """Rate limits, server errors and invalid requests are failures, never refusals."""
    model = _model(images_server, max_retries=2, retry_delay=0.0)
    (image,) = model.generate([Instance(arguments=("rate limited once",))])
    assert image.getpixel((0, 0)) == RED and _prompts(images_server) == ["rate limited once"] * 2

    for prompt in ("overloaded", "wrong size"):
        with pytest.raises(RuntimeError, match=f"All 2 attempts failed for: {prompt}"):
            model.generate([Instance(arguments=(prompt,))])
    assert _prompts(images_server)[2:] == ["overloaded"] * 2 + ["wrong size"] * 2
