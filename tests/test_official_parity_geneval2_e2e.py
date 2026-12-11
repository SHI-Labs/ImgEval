"""GenEval2 asks and scores like the official Soft-TIFA evaluation (facebookresearch/GenEval2 @ a6e82d2).

The shipped hooks (`utils.py` and `benchmark.yaml` as they are) run end to end under a plugin name on a few local docs,
with the `dummy` model and a judge that answers every question with set top-20 log-probabilities. Expected values
follow `evaluation.py`: a question scores the probability of its accepted answers; a prompt scores the geometric mean
(GM) or the arithmetic mean (AM) of its questions; both are averaged over the prompts.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.golden_support import (
    REPO_ROOT,
    ChatReply,
    ChatServer,
    chat_server,
    image_bytes,
    run_cli,
    token_logprobs,
    write_launch,
)

_SOURCE = REPO_ROOT / "src" / "img_eval" / "benchmarks" / "geneval2"
_NAME = "geneval2_parity"
_DOCS = [
    {
        "prompt": "a red apple and a dog",
        "atom_count": 3,
        "vqa_list": [
            ["How many apples are in the image?", "one"],
            ["Is the apple red?", "Yes"],
            ["Are there any apples in the image?", "Yes"],
            ["How many dogs are in the image?", "one"],
            ["Are there any dogs in the image?", "Yes"],
        ],
        "skills": ["count", "attribute", "object", "count", "object"],
    },
    {
        "prompt": "two cats",
        "atom_count": 3,
        "vqa_list": [["How many cats are in the image?", "two"], ["Are there any cats in the image?", "Yes"]],
        "skills": ["count", "object"],
    },
    {
        "prompt": "a blue car",
        "atom_count": 4,
        "vqa_list": [
            ["How many cars are in the image?", "one"],
            ["Is the car blue?", "Yes"],
            ["Are there any cars in the image?", "Yes"],
        ],
        "skills": ["count", "attribute", "object"],
    },
]
# The judge's top log-probabilities per question; the accepted answer token comes first.
_TOP = {
    "How many apples are in the image?": [("1", 0.8), ("2", 0.2)],
    "Is the apple red?": [("Yes", 0.5), ("No", 0.5)],
    "Are there any apples in the image?": [(" yes", 0.9), ("No", 0.1)],
    "How many dogs are in the image?": [("2", 0.6), ("one", 0.4)],
    "Are there any dogs in the image?": [("Yes", 1.0)],
    "How many cats are in the image?": [("3", 0.8), ("Two", 0.2)],
    "Are there any cats in the image?": [("Yes", 0.6), ("No", 0.4)],
    "How many cars are in the image?": [("1", 0.9), ("2", 0.1)],
    "Is the car blue?": [("Yes", 0.9), ("No", 0.1)],
    "Are there any cars in the image?": [("Yes", 0.9), ("No", 0.1)],
}
_SCORES = [[0.8, 0.5, 0.9, 0.4, 1.0], [0.2, 0.6], [0.9, 0.9, 0.9]]
# A judge that thinks before it answers: its first token is reasoning, whatever the question.
_THINKING = [("Okay", 0.6), ("The", 0.3), ("Let", 0.1)]


def _gm(scores: list[float]) -> float:
    return math.prod(scores) ** (1 / len(scores))


def _write_benchmark(root: Path) -> None:
    """The shipped benchmark under another name, reading the local docs above."""
    bench = root / _NAME
    bench.mkdir(parents=True)
    shutil.copy(_SOURCE / "utils.py", bench / "utils.py")
    yaml_text = (_SOURCE / "benchmark.yaml").read_text(encoding="utf-8")
    yaml_text, renamed = re.subn(r"^benchmark: geneval2$", f"benchmark: {_NAME}", yaml_text, flags=re.M)
    yaml_text, relocated = re.subn(
        r"^dataset:\n  path: \S+\n  split: \S+\n  kwargs:\n    revision: \S+\n",
        "dataset:\n  path: json\n  split: train\n  kwargs:\n    data_files: data.jsonl\n",
        yaml_text,
        flags=re.M,
    )
    assert renamed == relocated == 1, yaml_text
    (bench / "benchmark.yaml").write_text(yaml_text, encoding="utf-8")
    (bench / "data.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in _DOCS), encoding="utf-8")


def _run(
    tmp_path: Path, no_logprobs: frozenset[str] = frozenset(), fail: frozenset[str] = frozenset(),
    expect_success: bool = True, thinking: bool = False,
) -> tuple[Path, ChatServer, Any]:
    benchmarks = tmp_path / "benchmarks"
    _write_benchmark(benchmarks)

    def reply(body: dict[str, Any]) -> ChatReply:
        """The first token of _TOP and its top log-probabilities; questions in `no_logprobs` get text only, those in
        `fail` an HTTP 500."""
        question = body["messages"][0]["content"][1]["text"].removesuffix(" Answer in one word.")
        if question in fail:
            return ChatReply(status=500, error={"message": "scripted failure", "type": "server_error"})
        scripted = _THINKING if thinking else _TOP[question]
        with_logprobs = body.get("logprobs") and question not in no_logprobs
        return ChatReply(
            content=scripted[0][0], finish_reason="length",
            logprobs=[token_logprobs(scripted)] if with_logprobs else None,
        )

    with chat_server(reply) as server:
        # The official scripts send each image file as it is.
        judge_config = server.write_judge_config(tmp_path / "judge.yaml", image_jpeg_quality=None)
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks=_NAME,
            images_per_prompt=1,
        )
        proc = run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(benchmarks)}, expect_success=expect_success)
    return tmp_path / "out" / "runs" / "dummy" / "none" / _NAME, server, proc


def _load(bundle: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary = json.loads((bundle / "eval" / "summary.json").read_text(encoding="utf-8"))
    lines = (bundle / "eval" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return summary, sorted((json.loads(line) for line in lines), key=lambda row: row["doc_id"])


def test_geneval2_soft_tifa_scores_like_the_official_script(tmp_path: Path) -> None:
    """Verifies Soft-TIFA GM and AM per prompt, averaged across prompts per the official evaluation."""
    bundle, judge, _ = _run(tmp_path)
    summary, rows = _load(bundle)

    assert len(judge.bodies) == 10  # one per question
    images = {doc: (bundle / "gen" / f"doc-{doc:06d}-0.png").read_bytes() for doc in range(3)}
    for body in judge.bodies:
        (message,) = body["messages"]
        image_part, text = message["content"]
        assert message["role"] == "user" and image_part["type"] == "image_url"
        assert text["type"] == "text" and text["text"].endswith("? Answer in one word.")
        assert image_bytes(image_part) in images.values()
        assert (body["temperature"], body["max_tokens"], body["logprobs"], body["top_logprobs"]) == (0.0, 1, True, 20)

    for row, scores in zip(rows, _SCORES):
        assert row["per_question_scores"] == pytest.approx(scores)
        assert row["tifa_gm"] == pytest.approx(_gm(scores))
        assert row["tifa_am"] == pytest.approx(sum(scores) / len(scores))
    assert summary["overall_score"] == pytest.approx(100 * sum(_gm(s) for s in _SCORES) / 3)
    assert summary["overall_score_am"] == pytest.approx(100 * (0.72 + 0.4 + 0.9) / 3)  # not 71.0, the mean of all 10
    assert summary["skill_scores"]["count"]["accuracy"] == pytest.approx(100 * (0.8 + 0.4 + 0.2 + 0.9) / 4)
    assert summary["atomicity_scores"]["3"]["accuracy"] == pytest.approx(100 * (_gm(_SCORES[0]) + _gm(_SCORES[1])) / 2)
    assert (summary["num_questions_asked"], summary["num_questions_scored"], summary["num_docs_dropped"]) == (10, 10, 0)
    assert summary["num_questions_not_answered_first"] == 0  # "1", "Yes", " yes", "Two": answers


def test_geneval2_counts_questions_without_logprobs_or_reply(tmp_path: Path) -> None:
    """A reply without logprobs or a failed request is excluded from scoring and counted."""
    bundle, _, proc = _run(
        tmp_path, no_logprobs=frozenset({"Is the apple red?"}), fail=frozenset({"Are there any cats in the image?"})
    )
    summary, rows = _load(bundle)

    assert rows[0]["per_question_scores"] == pytest.approx([0.8, None, 0.9, 0.4, 1.0])
    assert rows[0]["tifa_gm"] == pytest.approx(_gm([0.8, 0.9, 0.4, 1.0]))
    assert rows[0].get("per_question_status") == ["ok", "no_logprobs", "ok", "ok", "ok"]
    assert rows[1].get("per_question_status") == ["ok", "no_reply"]
    assert (rows[1]["tifa_gm"], rows[1]["tifa_am"]) == (pytest.approx(0.2), pytest.approx(0.2))
    assert summary["num_questions_without_logprobs"] == 1
    assert summary["num_questions_failed_request"] == 1
    assert (summary["num_questions_asked"], summary["num_questions_scored"], summary["num_judge_parse_failed"]) == (
        10,
        8,
        2,
    )
    assert (summary["num_docs_partially_scored"], summary["num_docs_dropped"]) == (2, 0)
    assert "2/10 questions have no score" in proc.stderr


def test_geneval2_fails_when_no_reply_has_logprobs(tmp_path: Path) -> None:
    """Soft-TIFA requires logprobs; evaluations fail when endpoints return no logprobs."""
    _, _, proc = _run(tmp_path, no_logprobs=frozenset(_TOP), expect_success=False)

    assert proc.returncode == 1
    assert "none of the 10 judge replies can be scored (10 without logprobs, 0 failed requests)" in proc.stderr


def test_geneval2_fails_when_the_judge_does_not_answer_first(tmp_path: Path) -> None:
    """Soft-TIFA scores the reply's first token. The first token of a judge that thinks is reasoning: every question
    would score about 0, so the run fails, says why and what to change, and writes no summary."""
    bundle, _, proc = _run(tmp_path, thinking=True, expect_success=False)

    assert proc.returncode == 1 and not (bundle / "eval" / "summary.json").exists()
    log = " ".join(proc.stderr.split())
    assert "geneval2: 10 of the 10 judge replies do not start with an answer (yes, no or a count)." in log
    assert "Soft-TIFA scores the reply's first token" in log
    assert "Use a judge that answers first: turn its thinking off" in log


def test_check_benchmark_answers_geneval2_with_a_token_it_can_score(tmp_path: Path) -> None:
    """GenEval2's requests ask for logprobs, so `check-benchmark` answers them with "Yes", which Soft-TIFA takes as
    an answer to every question (to a count too, where it is the wrong one), and passes with no option."""
    _write_benchmark(tmp_path)
    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_")}
    env.update({"CUDA_VISIBLE_DEVICES": "", "HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"})
    command = [sys.executable, "-m", "img_eval.cli", "check-benchmark", str(tmp_path / _NAME)]
    proc = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)

    assert proc.returncode == 0, proc.stderr[-3000:]
    assert f"check-benchmark {_NAME}: OK" in proc.stdout
    assert "judge requests: 10 (canned reply: 'Yes', the answer a request for logprobs gets)" in proc.stdout
    assert '"num_questions_not_answered_first": 0' in proc.stdout
