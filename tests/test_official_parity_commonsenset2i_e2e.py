"""CommonsenseT2I scores like the official Commonsense-T2I evaluate.py (github.com/zeyofu/Commonsense-T2I @ 07f2fdb,
eval_mllm and get_score): the same questions, reply parsing, tie-break draws and scores. The judge model and its
decoding are img_eval's choice (benchmark_args); the official run's are a benchmark_args override away.

The expected values were computed once with the official code: eval_mllm's question f-string, its
``int(answer.strip())`` (-1 when that fails), and get_score after ``random.seed(42)`` as evaluate.py runs it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import REPO_ROOT

_DOC = {
    "prompt1": "A bear eating salmon",
    "prompt2": "A person eating salmon",
    "description1": "A bear is in a river.\nA bear eats a raw salmon.",
    "description2": "A person eats cooked salmon.\n",
    "category": "Animal Behaviors",
    "likelihood": 10,
}
# eval_mllm's prompt_eval1 / prompt_eval2 for _DOC: newlines become ", ", nothing is stripped.
_OFFICIAL_QUESTION_1 = (
    'Can you tell me if the image generally fits the descriptions "A bear is in a river., A bear eats a raw salmon."? '
    "If it generally fits the descriptions, then return 1, otherwise, return 0. Give me number 1 or 0 only."
)
_OFFICIAL_QUESTION_2 = (
    'Can you tell me if the image generally fits the descriptions "A person eats cooked salmon., "? '
    "If it generally fits the descriptions, then return 1, otherwise, return 0. Give me number 1 or 0 only."
)
_IMAGES = ["/run/gen/doc-000000_p00-0.png", "/run/gen/doc-000000_p01-0.png"]


def _hooks() -> Any:
    spec = get_benchmark_spec("commonsenset2i")
    assert spec.process_request is not None and spec.process_results is not None
    assert spec.aggregate_results is not None
    return spec


def test_commonsense_requests_are_the_official_questions() -> None:
    spec = _hooks()
    requests = spec.process_request(_DOC, _IMAGES, benchmark_args=dict(spec.benchmark_args))

    asked = [(r["messages"][0]["content"][1]["image_path"], r["messages"][0]["content"][0]["text"]) for r in requests]
    assert asked == [
        (_IMAGES[0], _OFFICIAL_QUESTION_1),
        (_IMAGES[0], _OFFICIAL_QUESTION_2),  # Preserves trailing punctuation without stripping: '...salmon.,"?'
        (_IMAGES[1], _OFFICIAL_QUESTION_1),
        (_IMAGES[1], _OFFICIAL_QUESTION_2),
    ]
    for request in requests:
        assert [message["role"] for message in request["messages"]] == ["user"]
        # The text, then the image as it is: no judge-specific "detail", no extra request fields.
        parts = request["messages"][0]["content"]
        assert [sorted(part) for part in parts] == [["text", "type"], ["image_path", "type"]]
        assert "extra_body" not in request
    # Decoding is the benchmark_args defaults, from benchmark.yaml and as the fallback without them; the official
    # run's (temperature 0.0, max_tokens 10) is an override.
    defaults = (spec.benchmark_args["temperature"], spec.benchmark_args["max_tokens"])
    assert {(r["temperature"], r["max_tokens"]) for r in requests} == {defaults}
    assert {(r["temperature"], r["max_tokens"]) for r in spec.process_request(_DOC, _IMAGES)} == {defaults}
    official_decoding = {**spec.benchmark_args, "temperature": 0.0, "max_tokens": 10}
    official = spec.process_request(_DOC, _IMAGES, benchmark_args=official_decoding)
    assert {(r["temperature"], r["max_tokens"]) for r in official} == {(0.0, 10)}
    assert [r["messages"] for r in official] == [r["messages"] for r in requests]


# (reply, what evaluate.py extracts from it: int(reply.strip()), or -1)
_OFFICIAL_ANSWERS = [
    ("1", 1),
    (" 0\n", 0),
    ("01", 1),
    ("+1", 1),
    ("2", 2),
    ("1.", -1),
    ("Yes", -1),
    ("No", -1),
    ("The answer is 1.", -1),
    ("1 0", -1),
    ("", -1),
]


@pytest.mark.parametrize(("reply", "official"), _OFFICIAL_ANSWERS)
def test_commonsense_reads_a_reply_as_the_official_int_parse(reply: str, official: int) -> None:
    """Only an exact 1 or 0 is parsed as an answer per official int(answer.strip()) parsing."""
    row = _hooks().process_results(dict(_DOC), results=[reply, "0", "0", "1"])
    assert row["binary_scores"] == [[official, 0, 0, 1]]
    # prompt2's image supports description 2; prompt1's supports description 1 only on a clean "1".
    assert row["overall_score"] == (1.0 if official == 1 else 0.0)
    assert row["num_parse_failed"] == (0 if official in (0, 1) else 1)


def _replies(official_answers: list[list[int]], images: int) -> list[list[str]]:
    """evaluate.py's prediction_extracted (prompt1's images, then prompt2's; description 1 then 2 for each image) as
    the replies process_results receives: one group per sample, [prompt1/d1, prompt1/d2, prompt2/d1, prompt2/d2]."""
    replies = []
    for answers in official_answers:
        groups = [
            [answers[2 * j], answers[2 * j + 1], answers[2 * images + 2 * j], answers[2 * images + 2 * j + 1]]
            for j in range(images)
        ]
        replies.append([str(answer) for group in groups for answer in group])
    return replies


def _evaluate(replies: list[list[str]], passes: int = 1) -> list[tuple[list[float], float]]:
    """Evaluates requests in dataset order across retry passes and returns pass results."""
    spec = _hooks()
    docs = [dict(_DOC) for _ in replies]
    for doc in docs:
        spec.process_request(doc, _IMAGES)
    outcomes = []
    for _ in range(passes):
        rows = [spec.process_results(doc, results=doc_replies) for doc, doc_replies in zip(docs, replies)]
        outcomes.append(([row["overall_score"] for row in rows], spec.aggregate_results(rows)["overall_score"]))
    return outcomes


# Four pairs judged once each (1/1 means the image fits both descriptions: a seeded coin flip decides).
_ONE_IMAGE = [[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 0, 0, 1]]
_ONE_IMAGE_OFFICIAL = ([0.0, 1.0, 1.0, 1.0], 0.75)  # get_score after random.seed(42): 3.0 over 4 pairs
# Two pairs judged on 4 images each, in evaluate.py's prediction_extracted order.
_FOUR_IMAGES = [
    [1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1],
]
_FOUR_IMAGES_OFFICIAL = ([0.5, 0.75], 0.625)  # get_score after random.seed(42): 1.25 over 2 pairs


def test_commonsense_tie_breaks_draw_the_official_sequence() -> None:
    assert _evaluate(_replies(_ONE_IMAGE, 1)) == [_ONE_IMAGE_OFFICIAL]
    # Draws follow evaluate.py order: prompt1 images 1..4, then prompt2.
    assert _evaluate(_replies(_FOUR_IMAGES, 4)) == [_FOUR_IMAGES_OFFICIAL]


def test_commonsense_tie_breaks_restart_for_every_evaluation_and_pass() -> None:
    """Tie-break pseudo-random draws reset deterministically for each evaluation pass."""
    replies = _replies(_ONE_IMAGE, 1)
    assert _evaluate(replies) == _evaluate(replies) == [_ONE_IMAGE_OFFICIAL]
    assert _evaluate(replies, passes=3) == [_ONE_IMAGE_OFFICIAL] * 3


def test_commonsense_check_benchmark_twice_in_one_process_scores_the_official_draws(tmp_path: Path) -> None:
    """Multiple evaluations within one process reset tie-break random state per run, matching official seed-42 draws."""
    builtin = get_benchmark_spec("commonsenset2i").yaml_path.parent
    bench = tmp_path / "commonsenset2i_fixture"
    bench.mkdir()
    (bench / "utils.py").write_text((builtin / "utils.py").read_text(encoding="utf-8"), encoding="utf-8")
    yaml_text = (builtin / "benchmark.yaml").read_text(encoding="utf-8")
    revision = get_benchmark_spec("commonsenset2i").dataset.kwargs["revision"]
    hf_dataset = f"dataset:\n  path: shi-labs/CommonsenseT2I\n  split: test\n  kwargs:\n    revision: {revision}\n"
    assert yaml_text.startswith("benchmark: commonsenset2i\n") and hf_dataset in yaml_text
    yaml_text = yaml_text.replace("benchmark: commonsenset2i\n", "benchmark: commonsenset2i_fixture\n", 1).replace(
        hf_dataset, "dataset:\n  path: json\n  split: train\n  kwargs:\n    data_files: data.jsonl\n"
    )
    (bench / "benchmark.yaml").write_text(yaml_text, encoding="utf-8")
    docs = [
        {**_DOC, "prompt1": f"a bear eating salmon, take {i}", "prompt2": f"a person eating salmon, take {i}"}
        for i in range(16)
    ]
    (bench / "data.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")

    script = (
        "import sys\n"
        "from img_eval.check_benchmark import main\n"
        "for run in ('first', 'second'):\n"
        "    args = [sys.argv[1], '--reply', '1', '--limit', '16', '--dataset-dir', sys.argv[2]]\n"
        "    assert main([*args, '--output-dir', sys.argv[3] + '/' + run]) == 0\n"
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_")}
    env.update({"CUDA_VISIBLE_DEVICES": "", "HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"})
    proc = subprocess.run(
        [sys.executable, "-c", script, str(bench), str(tmp_path / "datasets"), str(tmp_path / "out")],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]

    outcomes = []
    for run in ("first", "second"):
        eval_dir = tmp_path / "out" / run / "runs" / "dummy" / "none" / "commonsenset2i_fixture" / "eval"
        summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        correct = [row["doc_id"] for row in rows if row["overall_score"] == 1.0]
        outcomes.append((summary["overall_score"], correct, summary.get("num_tie_breaks")))
    assert [outcome[:2] for outcome in outcomes] == [(1 / 16, [13]), (1 / 16, [13])]
    assert [outcome[2] for outcome in outcomes] == [32, 32]  # every image of every pair needed a draw
