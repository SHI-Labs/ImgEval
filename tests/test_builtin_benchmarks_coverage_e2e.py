"""Opt-in: a complete run of a built-in benchmark reports full coverage when the judge's replies can be scored.

``coverage`` is the share of the documents that were to be scored that got a score. With every image present and a
judge whose reply each benchmark can score, that is 100% for every built-in benchmark: for ImgEdit too, whose
multi-turn documents are generated and, by design, not judged.

Needs the datasets in a local HF cache, like the other `benchmark_data` tests:
    IMG_EVAL_TEST_DATASET_DIR=/path/to/cache pytest -m benchmark_data
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import (
    DATASET_DIR,
    NEEDS_BENCHMARK_DATA,
    ChatReply,
    builtin_benchmarks,
    chat_server,
    run_cli,
    token_logprobs,
    write_launch,
)

pytestmark = NEEDS_BENCHMARK_DATA


def _yes_or_no_lines(question_text: str) -> str:
    """TIIF-Bench: one "yes" line per question listed between "Questions:" and the next blank line."""
    questions = question_text.split("Questions:\n", 1)[1].split("\n\n", 1)[0]
    return "\n".join("yes - it is" for line in questions.splitlines() if line.strip())


# (a phrase of the benchmark's judge question, a reply its parser scores), in the order they are tried.
_REPLIES: list[tuple[str, Any]] = [
    ("You are an impartial image quality judge", "yes"),  # arenat2ihard
    ("Give me number 1 or 0 only.", "1"),  # commonsenset2i
    (" Please answer yes or no.", "yes"),  # dpgbench
    ("You are a professional digital artist", '{"score": [7, 8], "reasoning": "fine"}'),  # gedit
    ("You are a professional visual aesthetics evaluator", "**Evaluation Summary**: fine\n**Score**: 4"),  # longbench
    ("You are an experienced scientist", '{"description": "d", "scene score": 1, "reality score": 2}'),  # sciencet2i
    ("following 10 multiple-choice questions", "\n".join(["A: it is"] * 10)),  # spatialgeneval
    ("You are my assistant to", '{"score": 4, "explanation": "fine"}'),  # t2icompbench
    ("Text-to-Image Quality Evaluation Protocol", "Consistency: 2\nRealism: 1\nAesthetic Quality: 0"),  # wise
    ("answer a yes/no question", "yes"),  # t2icorebench
    ("following yes or no questions", _yes_or_no_lines),  # tiifbench
    ("Final Score", "Final Score: 5"),  # risebench
    ("diting", "Brief reasoning: fine.\nScore: 4"),  # imgedit: "editing instruction is :" / "Editing Instruction:"
]


def scoreable_reply(body: dict[str, Any]) -> ChatReply | str:
    """A reply that the benchmark asking can score, recognised by its question."""
    if body.get("logprobs"):  # geneval2 and lpdbench score the first token's top log-probabilities
        return ChatReply(content="Yes", logprobs=[token_logprobs([("Yes", 0.9), ("No", 0.1)])])
    contents = [message["content"] for message in body["messages"]]
    parts = [part for content in contents for part in (content if isinstance(content, list) else [content])]
    text = "\n".join(part if isinstance(part, str) else part.get("text", "") for part in parts)
    for phrase, reply in _REPLIES:
        if phrase in text:
            return reply(text) if callable(reply) else reply
    raise AssertionError(f"no reply for this question: {text[:200]!r}")


def _run(tmp_path: Path, benchmarks: list[str], dataset_limit: int, launch_lines: tuple[str, ...] = ()):
    dataset_dir = Path(DATASET_DIR).resolve()
    with chat_server(scoreable_reply) as judge:
        judge_config = judge.write_judge_config(tmp_path / "judge.yaml", batch_size=16, request_timeout=120)
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks=", ".join(benchmarks),
            images_per_prompt=1,
            dataset_dir=dataset_dir,
            dataset_limit=dataset_limit,
        )
        launch.write_text(launch.read_text(encoding="utf-8") + "".join(f"{line}\n" for line in launch_lines), "utf-8")
        proc = run_cli(launch, timeout=7200)
        asked = len(judge.bodies)
    runs = tmp_path / "out" / "runs" / "dummy" / "none"
    summaries = {name: json.loads((runs / name / "eval" / "summary.json").read_text("utf-8")) for name in benchmarks}
    return summaries, " ".join(proc.stderr.split()), asked


def test_every_judged_benchmark_is_fully_covered_when_its_replies_can_be_scored(tmp_path: Path) -> None:
    judged = [name for name in builtin_benchmarks() if get_benchmark_spec(name).process_request is not None]
    summaries, log, _ = _run(tmp_path, judged, dataset_limit=3)

    assert {name: summary["coverage"] for name, summary in summaries.items()} == dict.fromkeys(judged, 1.0)
    assert "coverage=" not in log  # the line that ends an evaluation mentions it only below 100%


def test_imgedit_multi_turn_documents_are_outside_the_coverage(tmp_path: Path) -> None:
    """The UGE and the multi-turn suite in full: 47 documents are judged and scored, 30 are only generated."""
    args = ("  benchmark_args:", "    suites: [uge, multiturn]")
    summaries, log, asked = _run(tmp_path, ["imgedit"], dataset_limit=-1, launch_lines=args)
    summary = summaries["imgedit"]

    assert asked == 47
    assert (summary["num_expected_samples"], summary["num_uge_scored"]) == (77, 47)
    assert (summary["num_not_judged"], summary["num_multiturn_not_judged"]) == (30, 30)
    assert summary["coverage"] == 1.0 and "coverage=" not in log
