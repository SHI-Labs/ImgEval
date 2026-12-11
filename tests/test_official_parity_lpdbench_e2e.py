"""LPD-Bench asks and scores like the official evaluation (basiclab/PromptMoG @ 80e7c78, eval_utils/eval_lpd.py).

The shipped hooks (`utils.py` and `benchmark.yaml` as they are) run end to end under a plugin name on two local docs,
with the `dummy` model and a judge that answers every question with set top-20 log-probabilities. Expected values
follow `eval_lpd.py`: a question scores the probability of the token "Yes" first, a category the mean over its
questions, and each category the mean over the prompts.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.golden_support import REPO_ROOT, ChatReply, chat_server, run_cli, token_logprobs, write_launch

_SOURCE = REPO_ROOT / "src" / "img_eval" / "benchmarks" / "lpdbench"
_NAME = "lpdbench_parity"
_DOCS = [
    {
        "prompt_id": 0,
        "theme": "Landscape Photography",
        "prompt": "  A Desert Canyon at Noon. ",
        "semantic_questions": ["Are there mesas?", "Is the sky blue?", "Are there shrubs?"],
        "semantic_description": ["a", "b", "c"],
        "spatial_questions": ["Is the canyon central?", "Is it a low angle?"],
        "spatial_description": ["d", "e"],
        "stylistic_questions": ["Are shadows sharp?", "Are tones warm?", "Is it high resolution?"],
        "stylistic_description": ["f", "g", "h"],
    },
    {
        "prompt_id": 1,
        "theme": "Urban Life",
        "prompt": "A Rainy Street.",
        "semantic_questions": ["Is it raining?"],
        "semantic_description": ["i"],
        "spatial_questions": ["Is the street receding?", "Are cars on the left?", "Is a shop on the right?",
                              "Is the camera at eye level?"],
        "spatial_description": ["j", "k", "l", "m"],
        "stylistic_questions": ["Is it moody?"],
        "stylistic_description": ["n"],
    },
]
# The judge's top log-probabilities per question; the first entry is the reply token. Only the token "Yes" counts.
_TOP = {
    "Are there mesas?": [("Yes", 0.9), ("No", 0.1)],
    "Is the sky blue?": [("No", 0.7), ("Yes", 0.3)],
    "Are there shrubs?": [("No", 0.6), (" Yes", 0.3), ("yes", 0.1)],
    "Is the canyon central?": [("Yes", 0.5), ("No", 0.5)],
    "Is it a low angle?": [("No", 1.0)],
    "Are shadows sharp?": [("Yes", 0.8), ("No", 0.2)],
    "Are tones warm?": [("Yes", 0.6), ("No", 0.4)],
    "Is it high resolution?": [("Yes", 0.7), ("No", 0.3)],
    "Is it raining?": [("Yes", 0.95), ("No", 0.05)],
    "Is the street receding?": [("Yes", 0.4), ("No", 0.6)],
    "Are cars on the left?": [("No", 0.8), ("Yes", 0.2)],
    "Is a shop on the right?": [("Yes", 1.0)],
    "Is the camera at eye level?": [("No", 0.9), ("Yes", 0.1)],
    "Is it moody?": [("Yes", 0.5), ("No", 0.5)],
}
_SUFFIX = " Please answer in Yes/No."
# A judge that thinks before it answers: its first token is reasoning, whatever the question.
_REASONING = [("Okay", 0.6), ("The", 0.3), ("Let", 0.1)]


def _write_benchmark(root: Path) -> None:
    """The shipped benchmark under another name, reading the local docs above."""
    bench = root / _NAME
    bench.mkdir(parents=True)
    shutil.copy(_SOURCE / "utils.py", bench / "utils.py")
    yaml_text = (_SOURCE / "benchmark.yaml").read_text(encoding="utf-8")
    yaml_text, renamed = re.subn(r"^benchmark: lpdbench$", f"benchmark: {_NAME}", yaml_text, flags=re.M)
    yaml_text, relocated = re.subn(
        r"^dataset:\n(  #.*\n)?  path: \S+\n  split: \S+\n  kwargs:\n    revision: \S+\n",
        "dataset:\n  path: json\n  split: train\n  kwargs:\n    data_files: data.jsonl\n",
        yaml_text,
        flags=re.M,
    )
    assert renamed == relocated == 1, yaml_text
    (bench / "benchmark.yaml").write_text(yaml_text, encoding="utf-8")
    (bench / "data.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in _DOCS), encoding="utf-8")


def _run(
    tmp_path: Path, no_logprobs: frozenset[str] = frozenset(), fail: frozenset[str] = frozenset(),
    reasoning: frozenset[str] = frozenset(), expect_success: bool = True,
):
    benchmarks = tmp_path / "benchmarks"
    _write_benchmark(benchmarks)

    def reply(body: dict[str, Any]) -> ChatReply:
        """The first token of _TOP and its top log-probabilities; questions in `no_logprobs` get text only, those in
        `fail` an HTTP 500, and those in `reasoning` the first token of a judge that thinks."""
        question = body["messages"][0]["content"][1]["text"].removesuffix(_SUFFIX)
        if question in fail:
            return ChatReply(status=500, error={"message": "scripted failure", "type": "server_error"})
        with_logprobs = body.get("logprobs") and question not in no_logprobs
        top = _REASONING if question in reasoning else _TOP[question]
        return ChatReply(
            content=top[0][0], finish_reason="length", logprobs=[token_logprobs(top)] if with_logprobs else None,
        )

    with chat_server(reply) as server:
        # eval_lpd.py sends each image as PNG.
        judge_config = server.write_judge_config(tmp_path / "judge.yaml", image_jpeg_quality=None)
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks=_NAME,
            images_per_prompt=1,
        )
        proc = run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(benchmarks)}, expect_success=expect_success)
    bundle = tmp_path / "out" / "runs" / "dummy" / "none" / _NAME
    if not expect_success:
        assert not (bundle / "eval" / "summary.json").exists()
        return None, [], server, proc
    summary = json.loads((bundle / "eval" / "summary.json").read_text(encoding="utf-8"))
    lines = (bundle / "eval" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return summary, sorted((json.loads(line) for line in lines), key=lambda row: row["doc_id"]), server, proc


def test_lpdbench_scores_like_the_official_script(tmp_path: Path) -> None:
    """P("Yes") per question (" Yes" / "yes" do not count), category means over questions, then over prompts."""
    summary, rows, judge, _ = _run(tmp_path)

    assert len(judge.bodies) == 14  # one per question
    asked = []
    for body in judge.bodies:
        (message,) = body["messages"]
        image_part, text = message["content"]
        assert message["role"] == "user" and image_part["type"] == "image_url"
        assert text["text"].endswith("?" + _SUFFIX)
        assert (body["temperature"], body["max_tokens"], body["logprobs"], body["top_logprobs"]) == (0.0, 1, True, 20)
        asked.append(text["text"].removesuffix(_SUFFIX))
    assert sorted(asked) == sorted(_TOP)

    first = {"semantic": (0.9 + 0.3 + 0.0) / 3, "spatial": (0.5 + 0.0) / 2, "stylistic": (0.8 + 0.6 + 0.7) / 3}
    second = {"semantic": 0.95, "spatial": (0.4 + 0.2 + 1.0 + 0.1) / 4, "stylistic": 0.5}
    assert rows[0]["per_question_scores"] == pytest.approx([0.9, 0.3, 0.0, 0.5, 0.0, 0.8, 0.6, 0.7])
    for row, expected in zip(rows, (first, second)):
        for category, value in expected.items():
            assert row[f"{category}_score"] == pytest.approx(value)
        assert row["overall_score"] == pytest.approx(sum(expected.values()) / 3)
    for category in first:
        assert summary[f"{category}_score"] == pytest.approx((first[category] + second[category]) / 2)
    assert summary["overall_score"] == pytest.approx(
        sum((first[c] + second[c]) / 2 for c in first) / 3
    )
    assert (summary["num_questions"], summary["num_questions_scored"]) == (14, 14)
    assert summary["num_questions_not_answered_first"] == 0
    assert (summary["num_judge_requests"], summary["num_judge_parse_failed"]) == (14, 0)
    assert [row["num_parse_failed"] for row in rows] == [0, 0]

    spec = importlib.util.spec_from_file_location("lpd_utils", _SOURCE / "utils.py")
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)  # type: ignore[union-attr]
    # gen_utils/dataset.py:29: images are generated from the stripped, lower-cased prompt
    assert utils.doc_to_generation_plan(_DOCS[0]) == [{"prompt": "a desert canyon at noon."}]


def test_lpdbench_leaves_out_questions_without_a_score(tmp_path: Path) -> None:
    """A reply without logprobs or a failed request leaves its question out of the category mean, and is counted."""
    summary, rows, _, proc = _run(
        tmp_path, no_logprobs=frozenset({"Are there mesas?"}), fail=frozenset({"Is it raining?"})
    )

    assert rows[0]["per_question_status"][:3] == ["no_logprobs", "ok", "ok"]
    assert rows[0]["semantic_score"] == pytest.approx((0.3 + 0.0) / 2)
    assert rows[1]["semantic_score"] is None and rows[1]["overall_score"] is None
    assert summary["semantic_score"] == pytest.approx(0.15)  # the prompt without a semantic score is left out
    assert (summary["num_questions_without_logprobs"], summary["num_questions_failed_request"]) == (1, 1)
    assert summary["num_questions_scored"] == 12
    assert "2/14 questions have no score" in proc.stderr
    # The counters every judge benchmark reports, which the run-level warning about unusable replies reads.
    assert (summary["num_judge_requests"], summary["num_judge_parse_failed"]) == (14, 2)
    assert [row["num_parse_failed"] for row in rows] == [1, 1]
    log = " ".join(proc.stderr.split())
    assert f"[EVALUATION] {_NAME}: 2 of 14 judge replies could not be used (summary: num_judge_parse_failed)" in log


def test_lpdbench_fails_when_the_judge_does_not_answer_first(tmp_path: Path) -> None:
    """The first token of a judge that thinks is reasoning: every question would score 0. The run fails, says why and
    what to change, and writes no summary."""
    _, _, judge, proc = _run(tmp_path, reasoning=frozenset(_TOP), expect_success=False)

    assert proc.returncode == 1 and len(judge.bodies) == 14
    log = " ".join(proc.stderr.split())
    assert "lpdbench: 14 of the 14 judge replies do not start with yes or no." in log
    assert "LPD-Bench scores the probability of 'Yes' as the reply's first token" in log
    assert "Use a judge that answers first: turn its thinking off" in log


def test_lpdbench_counts_a_few_replies_that_do_not_answer_first(tmp_path: Path) -> None:
    """Below half of the replies, a reply that starts with something else scores 0, as officially, and is counted."""
    summary, rows, _, _ = _run(tmp_path, reasoning=frozenset({"Are there mesas?", "Is it moody?"}))

    assert rows[0]["per_question_scores"] == pytest.approx([0.0, 0.3, 0.0, 0.5, 0.0, 0.8, 0.6, 0.7])
    assert [row["num_questions_not_answered_first"] for row in rows] == [1, 1]
    assert (summary["num_questions_scored"], summary["num_questions_not_answered_first"]) == (14, 2)
    assert summary["stylistic_score"] == pytest.approx(((0.8 + 0.6 + 0.7) / 3 + 0.0) / 2)


def test_check_benchmark_answers_lpdbench_with_a_token_it_can_score(tmp_path: Path) -> None:
    """LPD-Bench's requests ask for logprobs, so `check-benchmark` answers them with "Yes" and passes with no option.
    The reply for text, which starts with reasoning, is one LPD-Bench cannot score: given with `--reply`, the
    command fails, names the reply and says how to pass another."""
    _write_benchmark(tmp_path)
    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_")}
    env.update({"CUDA_VISIBLE_DEVICES": "", "HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"})

    def check(*args: str) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, "-m", "img_eval.cli", "check-benchmark", str(tmp_path / _NAME), *args]
        return subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)

    default = check()
    assert default.returncode == 0, default.stderr[-3000:]
    assert f"check-benchmark {_NAME}: OK" in default.stdout and '"overall_score": 1.0' in default.stdout
    assert "judge requests: 14 (canned reply: 'Yes', the answer a request for logprobs gets)" in default.stdout

    reasoning = check("--reply", "<think>checked</think> 3")
    assert reasoning.returncode == 1
    assert "14 of the 14 judge replies do not start with yes or no" in " ".join(reasoning.stderr.split())
    assert "answered with the canned reply '<think>checked</think> 3'; if the benchmark failed" in reasoning.stdout
    assert "pass --reply with an answer in the format it expects" in reasoning.stdout

    answered = check("--reply", "No")
    assert answered.returncode == 0, answered.stderr[-3000:]
    assert "(canned reply: 'No')" in answered.stdout and '"overall_score": 0.0' in answered.stdout
