"""A judge URL's user name and password stay out of logs and run records.

Credentials embedded in judge endpoint URLs are sanitized before logging or writing to results, manifests, and
debug logs.
"""

from __future__ import annotations

import socket
from pathlib import Path

from tests.golden_support import fake_judge_server, run_cli, write_launch

_PASSWORDS = ("s3cret-pass", "dead-pass")


def test_judge_urls_are_logged_and_recorded_without_their_credentials(tmp_path: Path) -> None:
    with socket.socket() as sock:  # a port nothing listens on: the second endpoint's requests fail
        sock.bind(("127.0.0.1", 0))
        dead_port = sock.getsockname()[1]
    with fake_judge_server() as judge:
        good_url = judge.url.replace("http://", "http://judge-user:s3cret-pass@")
        config = tmp_path / "judge.yaml"
        config.write_text(
            "backend: remote\napi_pool:\n"
            f"  - model: fake-judge\n    base_url: {good_url}\n    api_key: EMPTY\n    batch_size: 2\n"
            "    max_retries: 2\n    request_timeout: 30\n"
            f"  - model: fake-judge\n    base_url: http://judge-user:dead-pass@127.0.0.1:{dead_port}/v1\n"
            "    api_key: EMPTY\n    batch_size: 2\n    max_retries: 2\n    request_timeout: 30\n",
            encoding="utf-8",
        )
        launch = write_launch(
            tmp_path, ["    mllm_as_judge_config:", f"      config_path: {config}"], benchmarks="golden_t2i",
            images_per_prompt=1,
        )
        launch.write_text(launch.read_text(encoding="utf-8") + "  log_judge_responses: true\n", encoding="utf-8")
        proc = run_cli(launch, expect_success=False)

    assert "MLLM judge request failed" in proc.stderr, proc.stderr[-3000:]
    assert "http://<redacted>@127.0.0.1:" in proc.stderr
    records = [*tmp_path.rglob("run.log"), *tmp_path.rglob("judge_responses.jsonl"), *tmp_path.rglob("*.json*")]
    assert any(path.name == "judge_responses.jsonl" for path in records)
    assert any(path.name == "run_manifest.json" for path in records)
    for text, where in [(proc.stderr, "stderr"), *((path.read_text(encoding="utf-8"), str(path)) for path in records)]:
        for password in _PASSWORDS:
            assert password not in text, f"{password} in {where}"
