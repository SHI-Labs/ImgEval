"""A judge reply cut off at its token limit is not read as an answer.

When a thinking judge reply is truncated at max_tokens, incomplete reasoning must not be parsed as an answer.
The benchmark receives an empty reply to retry or drop. Single-token logprob evaluations (GenEval2) remain supported.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.golden_support import ChatReply, chat_server, run_cli, write_launch

_RUNAWAY = "Okay, the user wants a rating from 1 to 5. The apple looks like a 5, but let me check the table again, it"


def _runaway_judge(body: dict[str, Any]) -> str | ChatReply:
    """Replies "4", but to the red apple's request with reasoning cut off at max_tokens (no answer after it)."""
    if "red apple" in json.dumps(body["messages"]):
        return ChatReply(content=_RUNAWAY, finish_reason="length")
    return "4"


def test_a_reply_cut_off_at_its_token_limit_is_no_answer(tmp_path: Path) -> None:
    with chat_server(_runaway_judge) as judge:
        config = judge.write_judge_config(tmp_path / "judge.yaml")
        launch = write_launch(
            tmp_path, ["    mllm_as_judge_config:", f"      config_path: {config}"], benchmarks="golden_t2i",
            images_per_prompt=1,
        )
        proc = run_cli(launch)

    eval_dir = tmp_path / "out" / "runs" / "dummy" / "none" / "golden_t2i" / "eval"
    rows = {row["doc_id"]: row for row in map(json.loads, (eval_dir / "results.jsonl").read_text().splitlines())}
    assert rows[0]["evaluation"] == [""], "the red apple's cut-off reply reaches the benchmark empty"
    assert rows[0]["overall_score"] is None  # read as an answer, its "1" would score the apple 1.0
    assert [rows[doc]["overall_score"] for doc in (1, 2, 3)] == [4.0, 4.0, 4.0]
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert (summary["overall_score"], summary["num_judge_parse_failed"]) == (4.0, 1)
    assert "1 of 4 judge replies reached their token limit (max_tokens=16) before they finished" in proc.stderr
