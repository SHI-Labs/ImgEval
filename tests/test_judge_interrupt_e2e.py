"""An interrupt while the judge scores: Ctrl-C or SIGTERM cancels the requests in flight and logs nothing about them.

Requests left running each fail once the judge closes its client ("MLLM judge request failed (attempt 1/3 ...):
Connection error.", one warning per request) and are then destroyed in the middle of their retry ("Task was destroyed
but it is pending!", one block per request): about a thousand lines at the shipped concurrency of 512.

One cancellation per request is not enough either. A request that is opening its connection can absorb the
cancellation (anyio, under the HTTP client, takes it for the one it sends itself when the connection is made); the
request then completes, and the worker that waited for it, which had handed its own cancellation to the request,
takes the next one from the queue and works on alone until the judge gives up waiting for it.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from img_eval.config import JudgeConfig
from img_eval.evaluators.mllm.base import ScoringRequest
from img_eval.evaluators.mllm.openai_judge import OpenAIJudge
from tests.golden_support import GOLDEN_DIR, REPO_ROOT, chat_server, write_launch

_IN_FLIGHT = 8


def test_an_interrupted_judge_cancels_its_requests_and_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    release = threading.Event()

    def reply(body: dict[str, Any]) -> str:
        """A judge that takes its time; Ctrl-C arrives while it works on the first request."""
        if not release.is_set():
            time.sleep(0.3)  # the other requests are on their way
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            release.wait(30)
        return "3"

    payload = {"messages": [{"role": "user", "content": "Rate 1-5."}], "temperature": 0.0, "max_tokens": 8}
    with chat_server(reply, keep_alive=True) as server:
        config = JudgeConfig.model_validate(
            {"backend": "remote", "api_pool": [server.api(batch_size=_IN_FLIGHT, max_retries=3)]}
        )
        judge = OpenAIJudge(config)
        try:
            with caplog.at_level(logging.DEBUG), pytest.raises(KeyboardInterrupt):
                judge.generate_batch([ScoringRequest(f"r{index}", payload) for index in range(_IN_FLIGHT)])
            with caplog.at_level(logging.DEBUG):
                judge.close()
                gc.collect()  # a task that was still pending is reported when it is collected
        finally:
            release.set()

    logged = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert logged == []


@pytest.mark.parametrize("absorbed", [0, 3])
def test_an_interrupt_with_hundreds_of_requests_in_flight_stops_the_judge_at_once(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, absorbed: int
) -> None:
    """512 requests in flight and thousands waiting, as with the shipped judge configs. With ``absorbed``, that many
    requests swallow the cancellation and go on, as a request that is connecting can: the judge still stops within
    about two seconds, starts no request after the interrupt and logs nothing."""
    in_flight, waiting, interrupt_at = 512, 2500, 700
    signalled: list[float] = []

    def reply(body: dict[str, Any]) -> str:
        if len(server.requests) == interrupt_at:
            signalled.append(time.monotonic())
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        return "3"

    payload = {"messages": [{"role": "user", "content": "Rate 1-5."}], "temperature": 0.0, "max_tokens": 8}
    with chat_server(reply, keep_alive=True) as server:
        config = JudgeConfig.model_validate(
            {"backend": "remote", "api_pool": [server.api(batch_size=in_flight, max_retries=3)]}
        )
        judge = OpenAIJudge(config)
        completions = judge._remote_endpoints[0].client.chat.completions
        send, started, swallowed = completions.create, [], []

        async def create(**request: Any) -> Any:
            started.append(time.monotonic())
            try:
                return await send(**request)
            except asyncio.CancelledError:
                if len(swallowed) >= absorbed:
                    raise
                swallowed.append(time.monotonic())
                return await send(**request)  # the request goes on

        monkeypatch.setattr(completions, "create", create)
        try:
            with caplog.at_level(logging.DEBUG), pytest.raises(KeyboardInterrupt):
                judge.generate_batch([ScoringRequest(f"r{index}", payload) for index in range(in_flight + waiting)])
            stopped = time.monotonic()
        finally:
            with caplog.at_level(logging.DEBUG):
                judge.close()
                gc.collect()

    assert len(swallowed) == absorbed
    assert stopped - signalled[0] < 2.5, "the judge went on working after the interrupt"
    late = [moment for moment in started if moment > signalled[0] + 0.25]
    assert late == [], f"{len(late)} requests were started after the interrupt"
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []


def _judged_launch(tmp_path: Path, judge_url: str) -> Path:
    judge_config = tmp_path / "judge.yaml"
    judge_config.write_text(
        "backend: remote\n"
        f"api_pool: [{{model: slow-judge, base_url: {judge_url}, api_key: EMPTY, batch_size: {_IN_FLIGHT}, "
        "max_retries: 3, request_timeout: 60}]\n",
        encoding="utf-8",
    )
    return write_launch(
        tmp_path, ["    mllm_as_judge_config:", f"      config_path: {judge_config}"], benchmarks="golden_t2i"
    )


@pytest.mark.parametrize("interrupt", [signal.SIGINT, signal.SIGTERM])
def test_a_run_interrupted_while_the_judge_scores_ends_quietly(tmp_path: Path, interrupt: signal.Signals) -> None:
    """`img_eval` itself: the exit status is the signal's (130, 143) and the log ends without a line per request."""
    release = threading.Event()

    def reply(body: dict[str, Any]) -> str:
        release.wait(120)
        return "3"

    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_INTERNAL_")}
    env.update(
        {
            "IMG_EVAL_BENCHMARK_PATHS": str(GOLDEN_DIR / "benchmarks"),
            "CUDA_VISIBLE_DEVICES": "",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
        }
    )
    with chat_server(reply, keep_alive=True) as server:
        launch = _judged_launch(tmp_path, server.url)
        # Its own process group, signalled as a whole for SIGINT: what Ctrl-C does to a terminal's foreground job.
        proc = subprocess.Popen(
            [sys.executable, "-m", "img_eval.cli", str(launch)],
            cwd=REPO_ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 240
            while not server.requests:
                assert proc.poll() is None and time.monotonic() < deadline, "the judge was never asked"
                time.sleep(0.05)
            time.sleep(0.5)  # the other requests are on their way
            if interrupt == signal.SIGINT:
                os.killpg(proc.pid, signal.SIGINT)
            else:
                proc.send_signal(signal.SIGTERM)
            _, stderr = proc.communicate(timeout=120)
        finally:
            release.set()
            if proc.poll() is None:
                proc.kill()

    assert proc.returncode == 128 + interrupt, stderr[-2000:]
    for noise in ("MLLM judge request failed", "Task was destroyed", "Traceback"):
        assert noise not in stderr, stderr[-3000:]
    assert ("Interrupted" in stderr) == (interrupt == signal.SIGINT)
