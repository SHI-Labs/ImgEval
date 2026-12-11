"""Reward models served over an OpenAI-compatible API: failed requests are not scores.

`img_eval` runs UnifiedReward against a local fake server that fails one prompt with HTTP 500, answers another
without its three scores, and answers the rest. Failed samples must be left out of the averages and counted, not
scored 0; a benchmark where every request fails must fail.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.golden_support import ChatReply, ChatServer, chat_server, run_cli, write_launch


def _scores(alignment: int, coherence: int, style: int) -> str:
    return f"Alignment Score (1-5): {alignment}\nCoherence Score (1-5): {coherence}\nStyle Score (1-5): {style}"


# golden_t2i prompts -> fake server behaviour
REPLIES = {
    "a red apple on a wooden table": 500,
    "two cats sleeping on a sofa": "I am not sure.",
    "a blue car parked next to a tree": _scores(5, 5, 5),
    "three yellow balloons in the sky": _scores(1, 2, 3),
}


def _reply(body: dict[str, Any]) -> str | int:
    """What REPLIES gives for the prompt of the request."""
    text = json.dumps(body["messages"])
    return next(value for prompt, value in REPLIES.items() if prompt in text)


def _launch(tmp_path: Path, server: ChatServer) -> Path:
    server.write_api_config(tmp_path / "reward_api.yaml", "fake-reward")
    profiles = tmp_path / "reward_profiles.yaml"
    profiles.write_text(
        "unifiedreward:\n  inference_backend: openai\n  config_path: reward_api.yaml\n"
        "  backend_kwargs: {max_new_tokens: 64}\n",
        encoding="utf-8",
    )
    return write_launch(
        tmp_path,
        ["    reward_model_config:", "      backend: unifiedreward", f"      config_path: {profiles}"],
        benchmarks="golden_t2i",
        images_per_prompt=1,
    )


def test_failed_reward_requests_are_counted_not_scored_zero(tmp_path: Path) -> None:
    with chat_server(_reply) as server:
        run_cli(_launch(tmp_path, server))

    eval_dir = tmp_path / "out" / "runs" / "dummy" / "none" / "golden_t2i" / "eval_unifiedreward"
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    # Only the two complete replies (means 5.0 and 2.0) are scores; the HTTP 500 and the reply without scores are
    # failures.
    assert summary["overall_score"] == 3.5
    assert summary["num_evaluated"] == 2
    assert summary["num_samples_failed"] == 2
    assert summary["category_scores"] == {
        "count": {"num_evaluated": 1, "overall_score": 2.0},
        "object": {"num_evaluated": 1, "overall_score": 5.0},
    }
    rows = [json.loads(line) for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["overall_score"] for row in rows] == [None, None, 5.0, 2.0]
    assert [row.get("num_samples_failed", 0) for row in rows] == [1, 1, 0, 0]


def test_benchmark_fails_when_every_reward_request_fails(tmp_path: Path) -> None:
    with chat_server(lambda body: 500) as server:
        proc = run_cli(_launch(tmp_path, server), expect_success=False)

    assert proc.returncode == 1
    assert "All 4 reward requests failed" in proc.stderr
    eval_dir = tmp_path / "out" / "runs" / "dummy" / "none" / "golden_t2i" / "eval_unifiedreward"
    assert not (eval_dir / "summary.json").exists()


def test_replies_without_a_score_are_resent(tmp_path: Path) -> None:
    """When a reply is cut off before its scores, configuring parse_retry_max_rounds retries the request."""
    cats = "two cats sleeping on a sofa"
    cut_off = [ChatReply(content="Alignment Score (1-5): 4\nCoherence Score (1-5): 4\nStyle", finish_reason="length")]

    def reply(body: dict[str, Any]) -> str | int | ChatReply:
        """Answers "two cats" first with a reply cut off at `max_new_tokens` before its last score, then in full; the
        other prompts as in REPLIES."""
        if cats not in json.dumps(body["messages"]):
            return _reply(body)
        return cut_off.pop() if cut_off else _scores(4, 4, 4)

    with chat_server(reply) as server:
        launch = _launch(tmp_path, server)
        profiles = tmp_path / "reward_profiles.yaml"
        profiles.write_text(profiles.read_text(encoding="utf-8") + "  parse_retry_max_rounds: 2\n", encoding="utf-8")
        proc = run_cli(launch)

    assert sum(cats in json.dumps(body["messages"]) for body in server.bodies) == 2
    assert "Parse-retry round 1/2: resending 1 reward request(s)" in proc.stderr
    eval_dir = tmp_path / "out" / "runs" / "dummy" / "none" / "golden_t2i" / "eval_unifiedreward"
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["num_samples_failed"] == 1  # the HTTP 500
    rows = [json.loads(line) for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["overall_score"] for row in rows] == [None, 4.0, 5.0, 2.0]
