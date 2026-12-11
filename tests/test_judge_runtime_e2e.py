"""The judge runtime: the managed local judge (`backend: local`) starts its own vLLM server and talks only to that
server, and one judge serves batch after batch (a session's benchmarks) through the same clients.

A fake `vllm serve` (a small HTTP server that reads the serve config it is given) stands in for vLLM on CPU, and an
empty `vllm` package on `sys.path` for the installed one.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from img_eval.config import JudgeConfig
from img_eval.evaluators.mllm import openai_judge
from img_eval.evaluators.mllm.base import ScoringRequest, ScoringResponse
from tests.golden_support import ChatReply, ChatServer, chat_server

_FAKE_VLLM = """
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import yaml

with open(sys.argv[sys.argv.index("--config") + 1], encoding="utf-8") as handle:
    config = yaml.safe_load(handle)
if os.environ.get("FAKE_VLLM_RECORD"):
    with open(os.environ["FAKE_VLLM_RECORD"], "w", encoding="utf-8") as handle:
        json.dump(config, handle)
if os.environ.get("FAKE_VLLM_RECORD_USAGE_STATS"):
    with open(os.environ["FAKE_VLLM_RECORD_USAGE_STATS"], "w", encoding="utf-8") as handle:
        json.dump(os.environ.get("VLLM_NO_USAGE_STATS"), handle)
names = config.get("served-model-name") or [config["model"]]
if os.environ.get("FAKE_VLLM_PID"):
    with open(os.environ["FAKE_VLLM_PID"], "w", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
if os.environ.get("FAKE_VLLM_NEVER_READY"):
    import time
    time.sleep(3600)
marker = os.environ.get("FAKE_VLLM_STALL_ONCE")
if marker and not os.path.exists(marker):  # like vLLM 0.26 that lost a race for its port
    open(marker, "w").close()
    print("INFO:     Application startup complete.", flush=True)
    import time
    time.sleep(3600)


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"object": "list", "data": [{"id": name, "object": "model"} for name in names]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        reply = f"{names[0]} on port {config['port']}"
        if "chat_template_kwargs" in body:
            reply += f" with {json.dumps(body['chat_template_kwargs'], sort_keys=True)}"
        message = {"role": "assistant", "content": reply}
        self._send({"id": "x", "object": "chat.completion", "created": 0, "model": names[0],
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})

    def log_message(self, *args):
        pass


ThreadingHTTPServer((config["host"], int(config["port"])), Handler).serve_forever()
"""


@pytest.fixture(autouse=True)
def fake_vllm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "fake_vllm.py"
    script.write_text(_FAKE_VLLM, encoding="utf-8")
    (tmp_path / "site" / "vllm").mkdir(parents=True)
    (tmp_path / "site" / "vllm" / "__init__.py").touch()
    monkeypatch.syspath_prepend(str(tmp_path / "site"))  # the judge checks that `vllm` can be imported
    monkeypatch.setattr(
        openai_judge.OpenAIJudge,
        "_build_serve_command",
        lambda self, serve_config_path: [sys.executable, str(script), "--config", str(serve_config_path)],
    )
    monkeypatch.delenv("IMG_EVAL_ALLOW_PUBLIC_VLLM_BIND", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))  # the judge's serve config and server log


@contextmanager
def _server_already_on_a_port(model: str = "unrelated-judge") -> Iterator[int]:
    """Another run's judge, a shared judge server or a leftover vLLM."""
    with chat_server(lambda body: "the other server", models=[model]) as server:
        yield server.port


def _config(
    port: int | None = None, host: str | None = "127.0.0.1", extra_body: dict[str, Any] | None = None
) -> JudgeConfig:
    serve_config: dict[str, Any] = {"model": "requested-judge"}
    if host is not None:
        serve_config["host"] = host
    if port is not None:
        serve_config["port"] = port
    return JudgeConfig.model_validate(
        {
            "backend": "local",
            "api": {"batch_size": 2, "max_retries": 1, "request_timeout": 30, "extra_body": extra_body},
            "vllm": {"serve_config": serve_config, "startup_timeout_s": 60, "startup_poll_interval_s": 0.2},
        }
    )


def _ask(judge: openai_judge.OpenAIJudge) -> str:
    payload = {"messages": [{"role": "user", "content": "Rate 1-5."}], "temperature": 0.0, "max_tokens": 8}
    request = ScoringRequest("r0", payload)
    (response,) = judge.generate_batch([request])
    assert response.error is None, response.error
    return response.text


def test_a_local_judge_sends_its_api_extra_body() -> None:
    """Local judges pass `api.extra_body` (such as chat_template_kwargs) through to the serving endpoint."""
    judge = openai_judge.OpenAIJudge(_config(extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    try:
        reply = _ask(judge)
    finally:
        judge.close()
    assert re.fullmatch(r'requested-judge on port \d+ with \{"enable_thinking": false\}', reply), reply


def test_local_judge_moves_off_a_port_another_server_answers_on() -> None:
    with _server_already_on_a_port() as taken_port:
        judge = openai_judge.OpenAIJudge(_config(port=taken_port))
        try:
            reply = _ask(judge)
        finally:
            judge.close()

    match = re.fullmatch(r"requested-judge on port (\d+)", reply)
    assert match is not None, reply
    assert int(match.group(1)) != taken_port


def test_judges_starting_together_never_share_a_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Judges started at the same moment find the same port free (vLLM binds it only after starting up). The one
    whose server cannot bind it starts again elsewhere, and none takes the other's server, which serves the same
    model, for its own."""
    with _server_already_on_a_port(model="requested-judge") as taken_port:
        real_probe = openai_judge._bind_probe
        probed: list[int] = []

        def probe_before_the_other_judge_binds(host: str, port: int) -> int | None:
            if port == taken_port and not probed:
                probed.append(port)
                return port
            return real_probe(host, port)

        monkeypatch.setattr(openai_judge, "_bind_probe", probe_before_the_other_judge_binds)
        judge = openai_judge.OpenAIJudge(_config(port=taken_port))
        try:
            reply = _ask(judge)
        finally:
            judge.close()

    match = re.fullmatch(r"requested-judge on port (\d+)", reply)
    assert match is not None, reply
    assert int(match.group(1)) != taken_port


def test_judges_with_the_same_configured_port_claim_it_one_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """When multiple judges configure the same port, the first claims it and subsequent judges bind a free port."""
    with _server_already_on_a_port() as port:  # a port number that is certainly allocatable; freed below
        pass
    real_probe = openai_judge._bind_probe
    # Both judges look before either vLLM has bound the port.
    monkeypatch.setattr(openai_judge, "_bind_probe", lambda host, p: p if p == port else real_probe(host, p))
    first = openai_judge.OpenAIJudge(_config(port=port))
    try:
        second = openai_judge.OpenAIJudge(_config(port=port))
        try:
            replies = [_ask(first), _ask(second)]
        finally:
            second.close()
    finally:
        first.close()
    ports = [int(re.fullmatch(r"requested-judge on port (\d+)", reply).group(1)) for reply in replies]  # type: ignore[union-attr]
    assert ports[0] == port and ports[1] != port


def test_a_judge_server_that_starts_up_but_never_serves_is_started_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a judge server process hangs during startup without serving requests, it is terminated and restarted."""
    monkeypatch.setenv("FAKE_VLLM_STALL_ONCE", str(tmp_path / "stalled"))
    monkeypatch.setattr(openai_judge, "_SERVING_GRACE_S", 1.0)
    judge = openai_judge.OpenAIJudge(_config())
    try:
        assert re.fullmatch(r"requested-judge on port \d+", _ask(judge))
    finally:
        judge.close()
    assert (tmp_path / "stalled").is_file()


def test_local_judge_binds_loopback_unless_public_binding_is_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = tmp_path / "serve_config.json"
    monkeypatch.setenv("FAKE_VLLM_RECORD", str(record))
    openai_judge.OpenAIJudge(_config(host=None)).close()
    # vLLM listens on every interface when the config has no host.
    assert json.loads(record.read_text(encoding="utf-8"))["host"] == "127.0.0.1"

    for host in ("0.0.0.0", "0", "10.1.2.3"):
        with pytest.raises(ValueError, match="IMG_EVAL_ALLOW_PUBLIC_VLLM_BIND"):
            openai_judge.OpenAIJudge(_config(host=host))


def test_local_judge_server_sends_no_usage_statistics_unless_the_user_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """vLLM reports usage statistics unless VLLM_NO_USAGE_STATS=1. The judge starts its server with that set; a value
    in the user's environment is passed on as it is."""
    record = tmp_path / "usage_stats.json"
    monkeypatch.setenv("FAKE_VLLM_RECORD_USAGE_STATS", str(record))
    monkeypatch.delenv("VLLM_NO_USAGE_STATS", raising=False)
    openai_judge.OpenAIJudge(_config()).close()
    assert json.loads(record.read_text(encoding="utf-8")) == "1"

    monkeypatch.setenv("VLLM_NO_USAGE_STATS", "0")
    openai_judge.OpenAIJudge(_config()).close()
    assert json.loads(record.read_text(encoding="utf-8")) == "0"


def test_local_judge_needs_the_vllm_package_not_a_vllm_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The judge starts vLLM with its own interpreter, so it needs the package, not a `vllm` command: `img_eval` run
    by its path from an environment that is not activated (no `vllm` on PATH) starts its judge, and a `vllm` command
    of some other environment does not stand in for the package."""
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))  # no `vllm` executable anywhere on PATH
    judge = openai_judge.OpenAIJudge(_config())
    try:
        assert re.fullmatch(r"requested-judge on port \d+", _ask(judge))
    finally:
        judge.close()

    command = tmp_path / "bin" / "vllm"
    command.write_text("#!/bin/sh\nexit 97\n", encoding="utf-8")
    command.chmod(0o755)
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *args: None if name == "vllm" else find_spec(name, *args)
    )
    with pytest.raises(RuntimeError, match="requires the `vllm` package"):
        openai_judge.OpenAIJudge(_config())


def _judge_of(server: ChatServer, **api: Any) -> openai_judge.OpenAIJudge:
    """A remote judge whose one endpoint is ``server``; ``api`` sets its batch_size or max_retries."""
    config = JudgeConfig.model_validate({"backend": "remote", "api_pool": [server.api(**api)]})
    return openai_judge.OpenAIJudge(config)


@contextmanager
def _keep_alive_server(idle_timeout: float | None = None) -> Iterator[ChatServer]:
    """A server that answers "3" and keeps connections open, so that the client pools them, as vLLM and hosted APIs
    do."""
    with chat_server(lambda body: "3", keep_alive=True, idle_timeout=idle_timeout) as server:
        yield server


def test_one_judge_scores_batch_after_batch() -> None:
    """A judge session reuses HTTP client connections across benchmark batches without event loop closure errors."""
    payload = {"messages": [{"role": "user", "content": "Rate 1-5."}], "temperature": 0.0, "max_tokens": 8}
    with _keep_alive_server() as server:
        judge = _judge_of(server, batch_size=4)
        try:
            for batch in range(3):
                responses = judge.generate_batch([ScoringRequest(f"b{batch}-{index}", payload) for index in range(8)])
                assert [(response.text, response.error) for response in responses] == [("3", None)] * 8, batch
        finally:
            judge.close()


def test_max_tokens_minus_one_sends_no_limit() -> None:
    """`max_tokens: -1` (no limit) leaves max_tokens out of the request, so the server decides (vLLM: the rest of its
    context). 0 or another negative is an error."""
    messages = [{"role": "user", "content": "Rate 1-5."}]
    with _keep_alive_server() as server:
        judge = _judge_of(server, batch_size=2)
        try:
            responses = judge.generate_batch([
                ScoringRequest("unlimited", {"messages": messages, "temperature": 0.6, "max_tokens": -1}),
                ScoringRequest("limited", {"messages": messages, "temperature": 0.6, "max_tokens": 16}),
            ])
            (zero,) = judge.generate_batch(
                [ScoringRequest("zero", {"messages": messages, "temperature": 0.6, "max_tokens": 0})]
            )
        finally:
            judge.close()
    assert [response.error for response in responses] == [None, None]
    assert zero.error is not None and "max_tokens=0; expected a positive integer, or -1 for no limit" in zero.error
    sent = sorted((body.get("max_tokens", "absent") for body in server.bodies), key=str)
    assert sent == [16, "absent"]


def test_options_a_request_does_not_set_are_left_out_of_the_body() -> None:
    """A request carries the options it sets and no others: an unset option is absent, not sent as null."""
    messages = [{"role": "user", "content": "Rate 1-5."}]
    options = {"top_p": 0.9, "stop": ["\n"], "response_format": {"type": "json_object"}, "logprobs": True,
               "top_logprobs": 5, "extra_body": {"continue_final_message": True}}
    with _keep_alive_server() as server:
        judge = _judge_of(server, batch_size=1)
        try:
            responses = judge.generate_batch([
                ScoringRequest("plain", {"messages": messages, "temperature": 0.6, "max_tokens": 16}),
                ScoringRequest("options", {"messages": messages, "temperature": 0.6, "max_tokens": 16, **options}),
            ])
        finally:
            judge.close()
    assert [response.error for response in responses] == [None, None]
    plain, with_options = sorted(server.bodies, key=len)
    assert plain == {"model": "fake-judge", "messages": messages, "temperature": 0.6, "max_tokens": 16}
    assert with_options == {**plain, **{key: value for key, value in options.items() if key != "extra_body"},
                            "continue_final_message": True}


@contextmanager
def _context_limited_judge(limit: int, refusal: str) -> Iterator[tuple[openai_judge.OpenAIJudge, list[Any]]]:
    """A judge whose server refuses a request whose prompt (here: its messages' characters) and max_tokens exceed
    ``limit``, with ``refusal`` (HTTP 400, vLLM's error body). Yields the judge and the max_tokens of every request
    the server received."""
    sent: list[Any] = []

    def reply(body: dict[str, Any]) -> str | ChatReply:
        max_tokens, prompt = body.get("max_tokens"), len(json.dumps(body["messages"]))
        sent.append(max_tokens)
        if max_tokens is not None and prompt + max_tokens > limit:
            error = {"message": refusal, "type": "BadRequestError", "param": None, "code": 400}
            return ChatReply(status=400, error=error)
        return "3"

    with chat_server(reply, keep_alive=True) as server:
        judge = _judge_of(server, batch_size=1)
        try:
            yield judge, sent
        finally:
            judge.close()


def _rating_request(name: str, max_tokens: int, prompt: str = "Rate 1-5.") -> ScoringRequest:
    return ScoringRequest(
        name, {"messages": [{"role": "user", "content": prompt}], "temperature": 0.6, "max_tokens": max_tokens}
    )


@pytest.mark.parametrize(
    ("refusal", "for_every_prompt"),
    [
        ("max_tokens=32768 cannot be greater than max_model_len=max_total_tokens=16384. Please request fewer output "
         "tokens.", True),
        ("This model's maximum context length is 32768 tokens. However, you requested 32768 output tokens and your "
         "prompt contains 1200 input tokens, for a total of 33968 tokens. Please reduce the length of the input prompt "
         "or the number of requested output tokens.", False),
        ("max_tokens is too large: 32768. This model supports at most 16384 completion tokens, whereas you provided "
         "32768.", True),
    ],
    ids=["vllm-max-model-len", "vllm-context", "openai-output-limit"],
)
def test_a_server_that_refuses_max_tokens_gets_the_request_without_it(
    refusal: str, for_every_prompt: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A server that refuses a request's max_tokens (vLLM: prompt plus max_tokens above max-model-len; an API: above
    the model's output limit, e.g. GPT-4o's 16,384) gets the request again without it, so its own limit bounds the
    reply; the resend does not count as an attempt. A refusal that does not depend on the prompt also drops max_tokens
    from the endpoint's later requests for as many tokens; smaller ones (GenEval2's 1) still send theirs."""
    with _context_limited_judge(1000, refusal) as (judge, sent), caplog.at_level("WARNING", logger="img_eval"):
        first = judge.generate_batch([_rating_request("first", 32768)])
        later = judge.generate_batch(
            [_rating_request("again", 32768), _rating_request("more", 40000), _rating_request("small", 16)]
        )
    assert [(response.text, response.error) for response in first + later] == [("3", None)] * 4
    refused_again = [] if for_every_prompt else [32768, 40000]
    assert sorted(sent, key=str) == sorted([32768, None, None, None, 16, *refused_again], key=str)
    warnings = [record.getMessage() for record in caplog.records if "refused max_tokens=32768" in record.getMessage()]
    assert len(warnings) == 1, warnings
    assert refusal[:40] in warnings[0]


def test_a_refusal_for_a_long_prompt_keeps_max_tokens_for_shorter_ones() -> None:
    """A refusal that counts the prompt ("your prompt contains N input tokens") drops max_tokens for that request
    only: a shorter prompt still has room for the 32768 tokens that bound a reply repeating itself."""
    refusal = ("This model's maximum context length is 33000 tokens. However, you requested 32768 output tokens and "
               "your prompt contains 2000 input tokens, for a total of 34768 tokens.")
    with _context_limited_judge(33000, refusal) as (judge, sent):
        long_prompt = judge.generate_batch([_rating_request("long", 32768, prompt="x" * 2000)])
        short_prompt = judge.generate_batch([_rating_request("short", 32768)])
    assert [(response.text, response.error) for response in long_prompt + short_prompt] == [("3", None)] * 2
    assert sent == [32768, None, 32768]


def test_the_judge_does_not_reuse_a_connection_the_server_may_be_closing() -> None:
    """The judge client expires idle connections before server-side keep-alive timeouts close them, preventing
    in-flight connection errors across consecutive batches."""
    payload = {"messages": [{"role": "user", "content": "Rate 1-5."}], "temperature": 0.0, "max_tokens": 8}
    with _keep_alive_server() as server:
        judge = _judge_of(server, batch_size=1)
        try:
            for index in range(3):
                (response,) = judge.generate_batch([ScoringRequest(f"r{index}", payload)])
                assert response.error is None, response.error
                if index == 1:
                    time.sleep(1.5)
        finally:
            judge.close()
    first, second, third = (request.client_port for request in server.requests)  # one port per connection
    assert first == second, "back-to-back requests share a connection"
    assert third != second, "a connection idle for 1.5 s is not reused"


def test_the_judge_sends_requests_while_it_builds_a_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The judge client dispatches requests concurrently during batch construction rather than blocking the event
    loop until all requests are built, avoiding keep-alive timeouts on pooled connections."""
    fingerprint = openai_judge._request_fingerprint

    def slow_fingerprint(chat_payload: dict[str, Any]) -> str:
        time.sleep(0.05)
        return fingerprint(chat_payload)

    monkeypatch.setattr(openai_judge, "_request_fingerprint", slow_fingerprint)
    payload = {"messages": [{"role": "user", "content": "Rate 1-5."}], "temperature": 0.0, "max_tokens": 8}
    # Like uvicorn's keep-alive (5 s under vLLM): a connection without a request for 2 s is closed.
    with _keep_alive_server(idle_timeout=2.0) as server:
        judge = _judge_of(server, batch_size=64)
        try:
            judge.generate_batch([ScoringRequest(f"a{index}", payload) for index in range(4)])  # 4 connections open
            responses = judge.generate_batch([ScoringRequest(f"b{index}", payload) for index in range(60)])
        finally:
            judge.close()
    assert [response.error for response in responses if response.error] == []
    assert [response.text for response in responses] == ["3"] * 60


def _reasoning_parser_judge(body: dict[str, Any]) -> ChatReply:
    """vLLM with a reasoning parser: content is null and the text is in reasoning_content, both for a reply cut off at
    max_tokens while reasoning and for a model that leaves its answer there."""
    cut = "cut off" in json.dumps(body["messages"])
    reasoning = "The user is asking a simple yes/no question about the color of" if cut else "yes"
    return ChatReply(content=None, reasoning_content=reasoning, finish_reason="length" if cut else "stop")


def test_a_reply_cut_off_while_reasoning_is_not_read_as_an_answer() -> None:
    """With a reasoning parser, a reply cut off at max_tokens while reasoning is treated as empty rather than
    parsing partial reasoning thoughts as an answer."""
    requests = [
        ScoringRequest(name, {"messages": [{"role": "user", "content": text}], "temperature": 0.0, "max_tokens": 16})
        for name, text in (("cut", "cut off: is the apple red?"), ("done", "is the apple red?"))
    ]
    with chat_server(_reasoning_parser_judge) as server:
        judge = _judge_of(server, batch_size=2, max_retries=3)
        try:
            cut, done = judge.generate_batch(requests)
        finally:
            judge.close()
    assert (cut.text, cut.error) == ("", None)
    assert (done.text, done.error) == ("yes", None)
    asked = sorted("cut off" in json.dumps(body["messages"]) for body in server.bodies)
    assert asked == [False, True], "the cut-off request is asked once"


def test_an_image_that_does_not_decode_fails_only_its_request(tmp_path: Path) -> None:
    """An image file that fails to decode fails only its specific request, preventing raw unverified data from
    being transmitted to the judge endpoint."""
    good = tmp_path / "good.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(good)
    not_an_image = tmp_path / "id_rsa.png"
    not_an_image.write_text("-----BEGIN OPENSSH PRIVATE KEY----- secret", encoding="utf-8")

    def request(request_id: str, image: Path) -> ScoringRequest:
        content = [{"type": "image_path", "image_path": str(image)}, {"type": "text", "text": "Rate 1-5."}]
        payload = {"messages": [{"role": "user", "content": content}], "temperature": 0.0, "max_tokens": 8}
        return ScoringRequest(request_id, payload)

    with _keep_alive_server() as server:
        judge = _judge_of(server, batch_size=2)
        try:
            ok, broken = judge.generate_batch([request("ok", good), request("broken", not_an_image)])
        finally:
            judge.close()

    assert (ok.text, ok.error) == ("3", None)
    assert broken.error is not None and "Cannot decode image" in broken.error
    (sent,) = server.requests
    assert base64.b64encode(not_an_image.read_bytes()[:30]).decode()[:20] not in sent.raw.decode()


def test_an_image_part_s_detail_reaches_the_judge(tmp_path: Path) -> None:
    """Image parts preserve explicit detail settings (such as ``"detail": "low"``) in the request payload."""
    image = tmp_path / "doc-000000-0.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(image)
    content = [
        {"type": "image_path", "image_path": str(image), "detail": "low"},
        {"type": "image_url", "image_url": {"url": str(image), "detail": "high"}},
        {"type": "image_path", "image_path": str(image)},
        {"type": "text", "text": "Rate 1-5."},
    ]
    payload = {"messages": [{"role": "user", "content": content}], "temperature": 0.0, "max_tokens": 8}
    with _keep_alive_server() as server:
        judge = _judge_of(server, batch_size=1)
        try:
            (response,) = judge.generate_batch([ScoringRequest("r0", payload)])
        finally:
            judge.close()

    assert response.error is None
    (sent,) = server.bodies
    parts = sent["messages"][0]["content"]
    assert [part["image_url"].get("detail") for part in parts[:3]] == ["low", "high", None]
    assert all(part["image_url"]["url"].startswith("data:image/jpeg;base64,") for part in parts[:3])


def test_logged_replies_are_reused_only_for_the_same_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Logged judge responses are reused only when the request payload matches, preserving logprobs and preventing
    stale replies on parse retries."""
    monkeypatch.setenv(openai_judge.JUDGE_RESPONSE_LOG_ENV, str(tmp_path / "judge_responses.jsonl"))
    replies = ["garbled"]

    def reply(body: dict[str, Any]) -> ChatReply:
        """The scripted replies in turn ("3" once they run out), with logprobs when the request asks for them."""
        text = replies.pop(0) if replies else "3"
        top = {"token": text, "logprob": -0.25, "bytes": None}
        return ChatReply(content=text, logprobs=[{**top, "top_logprobs": [top]}] if body.get("logprobs") else None)

    def ask(question: str) -> ScoringResponse:
        payload = {
            "messages": [{"role": "user", "content": question}],
            "temperature": 0.0,
            "max_tokens": 8,
            "logprobs": True,
            "top_logprobs": 1,
        }
        (response,) = judge.generate_batch([ScoringRequest("doc-0", payload)])
        return response

    with chat_server(reply, keep_alive=True) as server:
        try:
            judge = _judge_of(server, batch_size=1)
            assert ask("Is it red?").text == "garbled"
            assert ask("Is it red?").text == "3"  # the parse retry reaches the judge
            judge.close()

            judge = _judge_of(server, batch_size=1)
            resumed = ask("Is it red?")  # a new run reuses the logged reply, logprobs included
            assert resumed.logprobs is not None
            assert (resumed.text, resumed.logprobs[0]["logprob"], len(server.requests)) == ("3", -0.25, 2)
            judge.close()

            judge = _judge_of(server, batch_size=1)
            assert ask("Is it blue?").text == "3"  # same request id, another question: sent again
            assert len(server.requests) == 3
        finally:
            judge.close()


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_ctrl_c_while_the_local_judge_loads_stops_its_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """vLLM runs in its own session, so Ctrl-C does not reach it: an interrupt during the (minutes-long) load stops
    the server the judge started, which would otherwise keep the GPU and the port."""
    pid_file = tmp_path / "server.pid"
    monkeypatch.setenv("FAKE_VLLM_NEVER_READY", "1")
    monkeypatch.setenv("FAKE_VLLM_PID", str(pid_file))

    def probe(*_args: Any, **_kwargs: Any) -> None:  # Ctrl-C once the server process runs
        if pid_file.is_file():
            raise KeyboardInterrupt
        raise ConnectionError("not up yet")

    monkeypatch.setattr(openai_judge.requests, "get", probe)
    with pytest.raises(KeyboardInterrupt):
        openai_judge.OpenAIJudge(_config())
    assert _gone(int(pid_file.read_text(encoding="utf-8")))
    assert not openai_judge._LIVE_SERVERS


_SIGTERM_DRIVER = """
import signal, sys, time

from img_eval import cli
from img_eval.config import JudgeConfig
from img_eval.evaluators.mllm import openai_judge

sys.path.insert(0, sys.argv[2])  # the directory of the stand-in `vllm` package
openai_judge.OpenAIJudge._build_serve_command = lambda self, serve_config_path: [
    sys.executable, sys.argv[1], "--config", str(serve_config_path)
]
signal.signal(signal.SIGTERM, cli._exit_on_sigterm)  # what `img_eval` installs
judge = openai_judge.OpenAIJudge(JudgeConfig.model_validate({
    "backend": "local",
    "vllm": {"serve_config": {"model": "requested-judge"}, "startup_poll_interval_s": 0.2},
}))
print("ready", flush=True)
time.sleep(3600)
"""


def test_sigterm_stops_the_local_judge_server(tmp_path: Path) -> None:
    """On SIGTERM (job preemption, `timeout`, `kill`) `img_eval` stops the judge server it started before it exits."""
    driver = tmp_path / "driver.py"
    driver.write_text(_SIGTERM_DRIVER, encoding="utf-8")
    pid_file = tmp_path / "server.pid"
    env = {**os.environ, "FAKE_VLLM_PID": str(pid_file), "CUDA_VISIBLE_DEVICES": "", "TMPDIR": str(tmp_path)}
    env.pop("IMG_EVAL_ALLOW_PUBLIC_VLLM_BIND", None)
    proc = subprocess.Popen(
        [sys.executable, str(driver), str(tmp_path / "fake_vllm.py"), str(tmp_path / "site")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    server_pid = None
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "ready", proc.stderr
        server_pid = int(pid_file.read_text(encoding="utf-8"))
        assert not _gone(server_pid)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=60) == 128 + signal.SIGTERM
        deadline = time.monotonic() + 10
        while not _gone(server_pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert _gone(server_pid)
    finally:
        proc.kill()
        if server_pid is not None and not _gone(server_pid):
            os.kill(server_pid, signal.SIGKILL)


def test_judge_sends_each_image_file_s_own_bytes(tmp_path: Path) -> None:
    """With image_jpeg_quality null, the judge sends image files in their original format without lossy re-encoding,
    falling back to PNG only for formats unsupported by chat APIs."""
    from img_eval.evaluators.mllm.openai_judge import OpenAIJudge

    png = tmp_path / "doc-000000-0.png"
    Image.new("RGB", (16, 8), (200, 30, 10)).save(png)
    assert OpenAIJudge._image_path_to_data_uri(str(png)) == (
        "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")
    )

    bmp = tmp_path / "source.bmp"
    Image.new("RGB", (16, 8), (1, 2, 3)).save(bmp)
    uri = OpenAIJudge._image_path_to_data_uri(str(bmp))
    assert uri.startswith("data:image/png;base64,")
    with Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as sent:
        assert sent.format == "PNG" and sent.getpixel((0, 0)) == (1, 2, 3)

    text = tmp_path / "notes.png"
    text.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot decode image"):
        OpenAIJudge._image_path_to_data_uri(str(text))


def test_judge_sends_images_as_jpeg_at_the_configured_quality(tmp_path: Path) -> None:
    """By default the judge re-encodes image files and in-memory images as JPEG q90; null keeps the file's bytes."""
    png = tmp_path / "doc-000000-0.png"
    Image.new("RGBA", (16, 8), (200, 30, 10, 255)).save(png)
    api = {"model": "fake-judge", "base_url": "http://127.0.0.1:9/v1", "api_key": "EMPTY"}

    judge = openai_judge.OpenAIJudge(JudgeConfig.model_validate({"backend": "remote", "api_pool": [api]}))
    try:
        with Image.open(png) as in_memory:
            in_memory.load()
            items = [{"type": "image_path", "image_path": str(png)}, {"type": "image", "image": in_memory}]
            for item in items:
                header, data = judge._convert_openai_content_item(item)["image_url"]["url"].split(",", 1)
                assert header == "data:image/jpeg;base64"
                expected = BytesIO()
                in_memory.convert("RGB").save(expected, format="JPEG", quality=90)
                assert base64.b64decode(data) == expected.getvalue()
    finally:
        judge.close()

    lossless = openai_judge.OpenAIJudge(
        JudgeConfig.model_validate({"backend": "remote", "api_pool": [api], "image_jpeg_quality": None})
    )
    try:
        part = lossless._convert_openai_content_item({"type": "image_path", "image_path": str(png)})
        assert part["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()
    finally:
        lossless.close()
