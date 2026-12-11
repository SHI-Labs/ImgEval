"""SpatialGenEval asks and scores like the official evaluation (AMAP-ML/SpatialGenEval @ 8b294b5).

The shipped hooks (`utils.py` and `benchmark.yaml` as they are) run end to end under a plugin name on a few local docs,
with the `dummy` model and a scripted judge. Expected values come from the official scripts: the prompt hashes from
`spatialgeneval_stage1_eval.format_questions_prompt`, the scores from its stage-1 reply check and stage-2 aggregation.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.golden_support import REPO_ROOT, ChatReply, ChatServer, chat_server, run_cli, write_launch

_SOURCE = REPO_ROOT / "src" / "img_eval" / "benchmarks" / "spatialgeneval"
_NAME = "spatialgeneval_parity"
_TYPES = ["Object", "Attribute", "Position", "Orientation", "Layout", "Comparison", "Proximity", "Occlusion", "Motion",
          "Causal"]
_ANSWERS = list("BADCADBCBA")
_CORRECT = "BADCADBCBA"
# sha256 of the official format_questions_prompt(questions) for each doc below.
_OFFICIAL_PROMPT_SHA256 = [
    "0faaf91d0681d8a1500ea8b6541b58152148f1c9d27f6a8ba096c858eb7b5f1b",
    "a882224e2a10b32c6e412795917bfcc4daa7bac37552065e155535fc565585d1",
    "be41e196ca5e29f55196336f223a0d392b8eb1a16677e51184840cc6d4da5f76",
    "a20d689f8feed341b178c60df7bf1dfac2456cba9dee1da904f1904251f71b02",
    "f552f85ac5470d5b9e2a840d4594e79423fb9f020e33990d3d9df494575d48b2",
]


def _doc(index: int) -> dict[str, Any]:
    questions = [
        f"[doc{index}] Question {q + 1} about the scene?  Options: A: one, B: two, C: three, D: four, E: None"
        for q in range(10)
    ]
    questions[0] = f"  {questions[0]} "  # the official script strips every question
    return {
        "id": f"{index + 1:06d}",
        "scene": "Forest" if index < 3 else "Beach",
        "prompt": f"a scene with the layout number {index}",
        "question_type": _TYPES,
        "questions": questions,
        "answers": _ANSWERS,
    }


def _reply(letters: str, style: str = "ok") -> str:
    lines = [f"{letter}: option {letter} - reason {q + 1}." for q, letter in enumerate(letters)]
    if style == "lower":
        lines = [line[0].lower() + line[1:] for line in lines]
    elif style == "numbered":
        lines = [f"{q + 1}. {line}" for q, line in enumerate(lines)]
    elif style == "header":
        lines = ["Here are my answers:", *lines]
    elif style == "short":
        lines = lines[:9]
    elif style == "think":
        return "<think>Looking at the image.</think>\n" + "\n".join(lines)
    return "\n".join(lines)


def _write_benchmark(root: Path, num_docs: int) -> None:
    """The shipped benchmark under another name, reading `num_docs` local docs."""
    bench = root / _NAME
    bench.mkdir(parents=True)
    shutil.copy(_SOURCE / "utils.py", bench / "utils.py")
    yaml_text = (_SOURCE / "benchmark.yaml").read_text(encoding="utf-8")
    yaml_text, renamed = re.subn(r"^benchmark: spatialgeneval$", f"benchmark: {_NAME}", yaml_text, flags=re.M)
    yaml_text, relocated = re.subn(
        r"^dataset:\n  path: \S+\n  split: \S+\n  kwargs:\n    revision: \S+\n",
        "dataset:\n  path: json\n  split: train\n  kwargs:\n    data_files: data.jsonl\n",
        yaml_text,
        flags=re.M,
    )
    assert renamed == relocated == 1, yaml_text
    (bench / "benchmark.yaml").write_text(yaml_text, encoding="utf-8")
    docs = "".join(json.dumps(_doc(index)) + "\n" for index in range(num_docs))
    (bench / "data.jsonl").write_text(docs, encoding="utf-8")


def _run(
    tmp_path: Path, script: Callable[[int, int], str | None], num_docs: int
) -> tuple[Path, ChatServer, dict[int, int]]:
    """Run the benchmark with a judge that answers the k-th request about a doc with script(doc, k), or fails it
    (HTTP 500) for None. Returns the run bundle, the judge and the number of requests per doc."""
    benchmarks = tmp_path / "benchmarks"
    _write_benchmark(benchmarks, num_docs)
    counts: dict[int, int] = defaultdict(int)

    def reply(body: dict[str, Any]) -> str | ChatReply:
        user_text = body["messages"][1]["content"][0]["text"]
        doc = int(re.search(r"\[doc(\d+)\]", user_text).group(1))  # type: ignore[union-attr]
        ordinal = counts[doc]
        counts[doc] += 1
        answer = script(doc, ordinal)
        if answer is None:
            return ChatReply(status=500, error={"message": "scripted failure", "type": "server_error"})
        return answer

    with chat_server(reply) as server:
        # The official scripts send each image file as it is.
        judge_config = server.write_judge_config(tmp_path / "judge.yaml", image_jpeg_quality=None)
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks=_NAME,
            images_per_prompt=1,
        )
        run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(benchmarks)})
    return tmp_path / "out" / "runs" / "dummy" / "none" / _NAME, server, counts


def _load(bundle: Path) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    summary = json.loads((bundle / "eval" / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (bundle / "eval" / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    return summary, {row["doc_id"]: row for row in rows}


def test_spatialgeneval_asks_the_official_question(tmp_path: Path) -> None:
    """The official stage-1 messages byte for byte: the prompt starts with a newline, "### Task Description: " ends
    with a space and every question is stripped; 5 requests per image. (The decoding is img_eval's choice.)"""
    bundle, judge, _ = _run(tmp_path, lambda doc, k: _reply(_CORRECT), num_docs=2)

    requests_by_doc: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for body in judge.bodies:
        requests_by_doc[int(re.search(r"\[doc(\d+)\]", json.dumps(body)).group(1))].append(body)  # type: ignore[union-attr]
    assert sorted(requests_by_doc) == [0, 1]
    for doc, bodies in requests_by_doc.items():
        assert len(bodies) == 5  # 5 rollouts
        image = (bundle / "gen" / f"doc-{doc:06d}-0.png").read_bytes()
        for body in bodies:
            system, user = body["messages"]
            assert system == {"role": "system", "content": "You are a professional image critic."}
            text, image_part = user["content"]
            assert text["type"] == "text" and image_part["type"] == "image_url"
            assert text["text"].startswith("\n### Task Description: \nYou are tasked with carefully examining")
            assert hashlib.sha256(text["text"].encode("utf-8")).hexdigest() == _OFFICIAL_PROMPT_SHA256[doc]
            header, _, data = image_part["image_url"]["url"].partition(",")
            assert header == "data:image/png;base64" and base64.b64decode(data) == image  # the file as it is


def test_spatialgeneval_scores_and_drops_docs_like_the_official_scripts(tmp_path: Path) -> None:
    """A reply counts only with exactly 10 lines, and each line's first character is its answer as is; a question is
    correct with 4 of 5 votes; a doc whose invalid reply remains invalid after 25 attempts is excluded and counted;
    per-question accuracy is rounded to 3 decimals before averaging."""
    scripts = {
        0: [_reply(_CORRECT, "think"), _reply(_CORRECT), _reply(_CORRECT), _reply("BADCAAAAAA"), _reply("C" * 10)],
        1: [_reply(_CORRECT)] * 3 + [_reply(_CORRECT, "lower"), _reply("C" * 10)],  # 'b' is not 'B'
        2: [_reply(_CORRECT)] * 3 + [_reply(_CORRECT, "numbered"), _reply("C" * 10)],  # answers '1', '2', ...
        3: [_reply(_CORRECT)] * 4 + [_reply(_CORRECT, "header")],  # 11 lines: the doc is dropped
        4: [_reply(_CORRECT)] * 4 + [_reply(_CORRECT, "short")],  # 9 lines: the doc is dropped
    }
    # Asked again, docs 3 and 4 get their invalid reply once more.
    bundle, _, counts = _run(tmp_path, lambda doc, k: scripts[doc][min(k, 4)], num_docs=5)
    summary, rows = _load(bundle)

    assert dict(counts) == {0: 5, 1: 5, 2: 5, 3: 25, 4: 25}  # the invalid reply alone, 20 more times

    assert rows[0]["per_question_scores"] == [1, 1, 1, 1, 1, 0, 0, 1, 0, 1]
    assert rows[1]["per_question_scores"] == [0, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    assert rows[2]["per_question_scores"] == [0, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    assert rows[2]["rollout_answers"].count("1234567891") == 1
    for doc in (3, 4):
        assert rows[doc]["dropped"] is True and rows[doc]["overall_score"] is None
        assert (rows[doc]["num_attempts"], rows[doc]["num_valid_replies"], rows[doc]["num_parse_failed"]) == (25, 4, 21)
    # Official stage 2: columns [.333, .333, .333, 1, .333, 0, 0, 1, 0, .333] (unrounded: 36.67 overall).
    assert summary["overall_score"] == pytest.approx(36.65)
    assert summary["basic_acc"] == pytest.approx(33.3)
    assert summary["spatial_acc"] == pytest.approx(37.4875)
    assert summary["question_type_scores"]["Orientation"] == {"accuracy": pytest.approx(100.0), "num_questions": 3}
    assert summary["question_type_scores"]["Causal"]["accuracy"] == pytest.approx(33.3)
    assert (summary["num_scored"], summary["num_docs_dropped"]) == (3, 2)
    assert (summary["num_judge_requests"], summary["num_judge_parse_failed"]) == (65, 42)
    assert summary["invalid_reply_rate"] == pytest.approx(42 / 65)


def test_spatialgeneval_asks_again_only_for_the_invalid_reply(tmp_path: Path) -> None:
    """An invalid reply is retried individually while keeping valid replies, matching official stage 1
    retry behavior."""

    def script(doc: int, k: int) -> str:
        if k < 4:
            return _reply(_CORRECT)
        return _reply(_CORRECT, "header") if k == 4 else _reply("E" * 10)

    bundle, _, counts = _run(tmp_path, script, num_docs=1)
    summary, rows = _load(bundle)

    assert counts[0] == 6  # the 5 rollouts, then the invalid one again
    assert rows[0]["per_question_scores"] == [1.0] * 10  # 4 kept replies outvote the new "E" one
    assert (summary["overall_score"], summary["num_docs_dropped"], summary["num_judge_parse_failed"]) == (100.0, 0, 1)


def test_spatialgeneval_spends_the_official_25_attempts_however_they_fall(tmp_path: Path) -> None:
    """Stage 1 allocates up to 25 attempts per image across rollouts and retries until 5 valid replies
    are collected."""
    valid, invalid = _reply(_CORRECT), _reply(_CORRECT, "header")
    scripts: dict[int, Callable[[int], str | None]] = {
        0: lambda k: invalid if 4 <= k < 9 else valid,  # one reply invalid 5 times, then valid
        1: lambda k: invalid if 4 <= k < 24 else valid,  # valid at the 25th attempt
        2: lambda k: valid if k < 2 else invalid,  # 3 replies never valid
        3: lambda k: None,  # every request fails
    }
    bundle, _, counts = _run(tmp_path, lambda doc, k: scripts[doc](k), num_docs=4)
    summary, rows = _load(bundle)

    assert dict(counts) == {0: 10, 1: 25, 2: 25, 3: 25}
    stats = {doc: (row["num_attempts"], row["num_valid_replies"], row["num_parse_failed"]) for doc, row in rows.items()}
    assert stats == {0: (10, 5, 5), 1: (25, 5, 20), 2: (25, 2, 23), 3: (25, 0, 25)}
    assert [rows[doc]["overall_score"] for doc in range(4)] == [100.0, 100.0, None, None]
    assert (summary["num_scored"], summary["num_docs_dropped"], summary["overall_score"]) == (2, 2, 100.0)
    assert (summary["num_judge_requests"], summary["num_judge_parse_failed"]) == (85, 73)
