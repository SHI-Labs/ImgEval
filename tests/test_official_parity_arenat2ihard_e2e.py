"""Arena-T2I-Hard scores like the official individual check mode (github.com/banyuanhao/Arena-T2I-Hard @ aa16a27,
score_benchmark.py --check_mode individual and faithfulness/gemini_faithfulness.py), the judge model and its decoding
aside: the same request per question, reply parsing, dependency gating, and image, prompt and overall means.

The expected values were computed once with the official code: check_batch in individual mode with a QwenClient whose
call returned the replies below, summary_score, score_one and aggregate.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import chat_server, image_bytes, run_cli, write_launch

_CHECK_SYSTEM_PROMPT_SHA256 = "beab724c27b1c139986110fba00393817062a0f1c8d7abeeddc2d6ebd64e4cbb"  # :104-118, 591 chars


def _question(qid: int, text: str, depends_on: list[int], kind: str = "faithfulness") -> dict[str, Any]:
    return {"id": qid, "question": text, "depends_on": depends_on, "type": kind}


_FOX = {
    "prompt_id": 7,
    "prompt": "A red fox sits beside a blue mailbox under a full moon; the mailbox reads HELLO.",
    "questions": [
        _question(0, "Is there a fox in the image?", []),
        _question(1, "Is the fox red?", [0]),
        _question(2, "Is the fox sitting?", [0]),
        _question(3, "Is there a mailbox in the image?", []),
        _question(4, "Is the mailbox blue?", [3]),
        _question(5, "Is the fox beside the mailbox?", [0, 3]),
        _question(6, "Does the mailbox show the word 'HELLO'?", [3]),
        _question(7, "Are the letters of 'HELLO' legible?", [6]),
        _question(8, "Is there a full moon in the sky?", []),
        _question(9, "Is the fox's fur rendered with fine detail?", [0], "aesthetics"),
        _question(10, "Is the overall composition balanced?", [], "aesthetics"),
    ],
}
_PENGUINS = {
    "prompt_id": 12,
    "prompt": "Two penguins wearing scarves.",
    "questions": [
        _question(0, "Are there penguins in the image?", []),
        _question(1, "Are there exactly two penguins?", [0]),
        _question(2, "Are the penguins wearing scarves?", [0]),
        _question(3, "Are the scarves rendered with realistic texture?", [2], "aesthetics"),
    ],
}
# The judge's reply to each question (by id) of image 0, then image 1.
_REPLIES = {
    7: [
        ["Yes", "yes", "Irrelevant", "no", "yes", "yes", "yes", "yes", "Maybe.", "yes", "no"],
        ["yes", "No, it is orange.", "<think>Its legs are folded under it.</think>\nyes", "Yes.", "YES", "yes",
         "Not sure", "yes", "yes", "yes", "yes"],
    ],
    12: [["yes", "yes", "irrelevant", "yes"], ["", "yes", "yes", "yes"]],
}


def test_arenat2ihard_requests_are_the_official_check_one_qwen_requests() -> None:
    spec = get_benchmark_spec("arenat2ihard")
    assert spec.process_request is not None
    image = "/run/gen/doc-000007-0.png"
    requests = spec.process_request(_FOX, [image], benchmark_args=dict(spec.benchmark_args))

    # One request per faithfulness question (--question_types faithfulness, the default), in order.
    faithfulness = [q["question"] for q in _FOX["questions"] if q["type"] == "faithfulness"]
    assert len(requests) == len(faithfulness) == 9
    for request, question in zip(requests, faithfulness):
        system, user = request["messages"]
        assert system["role"] == "system"
        assert hashlib.sha256(system["content"].encode("utf-8")).hexdigest() == _CHECK_SYSTEM_PROMPT_SHA256
        assert user["content"] == [
            {"type": "image_path", "image_path": image},
            {"type": "text", "text": f"[Original Prompt]\n{_FOX['prompt']}\n\n[Question]\n{question}"},
        ]
        assert (request["temperature"], request["max_tokens"]) == (0.6, 32768)
    # The questions column as datasets may return it, columns of values (score_benchmark.py:_normalize_record).
    columnar = {**_FOX, "questions": {key: [q[key] for q in _FOX["questions"]] for key in _FOX["questions"][0]}}
    assert spec.process_request(columnar, [image], benchmark_args=dict(spec.benchmark_args)) == requests

    # The official decoding (temperature 0.0, max_tokens 2048) and the other question types are overrides.
    official = spec.process_request(
        _FOX, [image], benchmark_args={"temperature": 0.0, "max_tokens": 2048, "question_types": "all"}
    )
    assert [r["messages"][1]["content"][1]["text"].split("[Question]\n")[1] for r in official] == [
        q["question"] for q in _FOX["questions"]
    ]
    assert {(r["temperature"], r["max_tokens"]) for r in official} == {(0.0, 2048)}
    assert len(spec.process_request(_FOX, [image], benchmark_args={"question_types": ["aesthetics"]})) == 2
    with pytest.raises(ValueError, match="question_types"):
        spec.process_request(_FOX, [image], benchmark_args={"question_types": ["faithfullness"]})


# (reply, the official parse_check_answer code): the first of yes / no / irrelevant found anywhere, in that order.
_OFFICIAL_PARSES = [
    ("yes", 1),
    ("Yes.", 1),
    ("NO", 0),
    ("irrelevant", -1),
    (" Irrelevant. ", -1),
    ("Not sure", 0),
    ("It cannot be determined.", 0),
    ("I don't know", 0),
    ("None", 0),
    ("Eyes closed", 1),
    ("No, yes", 1),
    ("<think>The answer is no.</think>yes", 1),
    ("<think>yes</think>\n\nno", 0),
    ("maybe", -2),
    ("uncertain", -2),
    ("N/A", -2),
]


@pytest.mark.parametrize(("reply", "official_code"), _OFFICIAL_PARSES)
def test_arenat2ihard_reply_parsing_is_the_official_parse_check_answer(reply: str, official_code: int) -> None:
    spec = get_benchmark_spec("arenat2ihard")
    assert spec.process_results is not None
    doc = {"prompt_id": 0, "prompt": "p", "questions": [_question(0, "Is there a cat?", [])]}
    row = spec.process_results(doc, results=[reply])
    assert row["answers"] == [[official_code]]
    assert row["overall_score"] == (1.0 if official_code == 1 else 0.0)
    assert (row["num_parse_failed"], row["retry_request_indices"]) == (int(official_code == -2), [])


def test_arenat2ihard_asks_again_only_for_empty_replies() -> None:
    """The official client makes 3 attempts at a request that fails; img_eval asks again for an empty reply (a failed
    request, a reply cut off at max_tokens, thoughts without an answer). Still empty, it is a -2, as the official "",
    and fails the questions that depend on it; a reply without yes / no / irrelevant is final."""
    spec = get_benchmark_spec("arenat2ihard")
    assert spec.process_results is not None
    doc = {
        "prompt_id": 0,
        "prompt": "p",
        "questions": [
            _question(0, "Is there a cat?", []),
            _question(1, "Is the cat orange?", [0]),
            _question(2, "Is there a mat?", []),
        ],
    }
    row = spec.process_results(doc, results=["", "maybe", "<think>Looking.</think>\n", "yes", "no", "yes"])
    assert row["retry_request_indices"] == [0, 2]
    assert row["answers"] == [[-2, -3, -2], [1, 0, 1]]
    assert row["image_scores"] == [0.0, 2 / 3]
    assert (row["num_parse_failed"], row["num_empty_replies"]) == (3, 2)

    # img_eval's addition: thoughts before a "</think>" whose "<think>" the chat template wrote are not the answer
    # (the official parser would find the "yes" in them).
    row = spec.process_results(doc, results=["Is it a yes? Looking closer, no.</think>no", "yes", "yes"])
    assert row["answers"] == [[0, -3, 1]]


@pytest.mark.parametrize(
    ("question_types", "answers", "image_scores", "prompt_scores", "overall"),
    [
        (
            ["faithfulness"],
            {
                7: [[1, 1, -1, 0, -3, -3, -3, -3, -2], [1, 0, 1, 1, 1, 1, 0, -3, 1]],
                12: [[1, 1, -1], [-2, -3, -3]],
            },
            {7: [0.2222222222222222, 0.6666666666666666], 12: [0.6666666666666666, 0.0]},
            {7: 0.4444444444444444, 12: 0.3333333333333333},
            0.38888888888888884,
        ),
        (
            "all",
            {
                7: [[1, 1, -1, 0, -3, -3, -3, -3, -2, 1, 0], [1, 0, 1, 1, 1, 1, 0, -3, 1, 1, 1]],
                12: [[1, 1, -1, -3], [-2, -3, -3, -3]],
            },
            {7: [0.2727272727272727, 0.7272727272727273], 12: [0.5, 0.0]},
            {7: 0.5, 12: 0.25},
            0.375,
        ),
    ],
)
def test_arenat2ihard_scores_like_score_benchmark_individual_mode(
    question_types: Any,
    answers: dict[int, list[list[int]]],
    image_scores: dict[int, list[float]],
    prompt_scores: dict[int, float],
    overall: float,
) -> None:
    """A question whose parent is not answered yes is skipped (-3) and fails, as are its descendants; the image scores
    its share of yes answers, the prompt the mean over its two images, the benchmark the mean over the prompts."""
    spec = get_benchmark_spec("arenat2ihard")
    assert spec.process_results is not None and spec.aggregate_results is not None
    args = {**spec.benchmark_args, "question_types": question_types}
    rows = []
    for doc in (_FOX, _PENGUINS):
        selected = [q["id"] for q in doc["questions"] if question_types == "all" or q["type"] in question_types]
        replies = [image[qid] for image in _REPLIES[doc["prompt_id"]] for qid in selected]  # image 0's, then image 1's
        rows.append(spec.process_results(doc, results=replies, benchmark_args=args))
    assert {row["prompt_id"]: row["answers"] for row in rows} == answers
    assert {row["prompt_id"]: row["image_scores"] for row in rows} == image_scores
    assert {row["prompt_id"]: row["overall_score"] for row in rows} == prompt_scores

    summary = spec.aggregate_results(rows, benchmark_args=args)
    assert summary["overall_score"] == overall
    assert (summary["num_scored"], summary["num_skipped"], summary["num_images"]) == (2, 0, 4)
    assert summary["num_judge_requests"] == sum(len(image) for prompt in answers.values() for image in prompt)
    counts = Counter(code for prompt in answers.values() for image in prompt for code in image)
    names = {1: "yes", 0: "no", -1: "irrelevant", -2: "parse_failed", -3: "skipped"}
    assert summary["answer_counts"] == {name: counts[code] for code, name in names.items()}
    assert (summary["num_judge_parse_failed"], summary["num_empty_replies"]) == (2, 1)  # "Maybe.", ""


def test_arenat2ihard_skips_a_prompt_without_questions_of_the_scored_types() -> None:
    """score_benchmark.py:75-78 skips such a prompt and aggregate leaves it out of the mean; with no prompt scored,
    overall_score is None where aggregate reports 0.0."""
    spec = get_benchmark_spec("arenat2ihard")
    assert spec.process_request is not None and spec.process_results is not None
    assert spec.aggregate_results is not None
    aesthetic_only = {"prompt_id": 3, "prompt": "p", "questions": [_question(0, "Is it balanced?", [], "aesthetics")]}
    assert spec.process_request(aesthetic_only, ["/run/gen/doc-000003-0.png"]) == []
    skipped = spec.process_results(aesthetic_only, results=[])
    assert (skipped["overall_score"], skipped["skipped"]) == (None, True)

    scored = spec.process_results(_PENGUINS, results=["yes", "no", "yes"])
    summary = spec.aggregate_results([scored, skipped])
    assert (summary["overall_score"], summary["num_scored"], summary["num_skipped"]) == (2 / 3, 1, 1)
    assert spec.aggregate_results([skipped])["overall_score"] is None


_E2E_DOCS = [
    {
        "prompt_id": 0,
        "prompt": "A sleeping cat on a mat.",
        "questions": [
            _question(0, "Is there a cat?", []),
            _question(1, "Is the cat orange?", [0]),
            _question(2, "Is there a mat?", []),
            _question(3, "Is the cat on the mat?", [0, 2]),
            _question(4, "Is the cat asleep?", [0]),
            _question(5, "Is the cat's fur detailed?", [0], "aesthetics"),
        ],
    },
    {
        "prompt_id": 1,
        "prompt": "A brown dog chasing a ball.",
        "questions": [
            _question(0, "Is there a dog?", []),
            _question(1, "Is there a ball?", []),
            _question(2, "Is the dog chasing the ball?", [0, 1]),
            _question(3, "Is the dog brown?", [0]),
        ],
    },
]
_E2E_REPLIES = {
    "Is the cat orange?": "Maybe.",
    "Is there a mat?": "no",
    "Is the cat on the mat?": "yes",
    "Is the cat asleep?": "yes",
    "Is there a dog?": "yes",
    "Is there a ball?": "irrelevant",
    "Is the dog chasing the ball?": "yes",
    "Is the dog brown?": "",
}


def _official_jpeg_sha256(path: Path) -> str:
    """The image as the official client sends it: opened as RGB (score_benchmark.py:86), JPEG quality 95
    (QwenClient.encode_image, gemini_faithfulness.py:288-293)."""
    buffer = io.BytesIO()
    Image.open(path).convert("RGB").save(buffer, format="JPEG", quality=95)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def test_arenat2ihard_run_asks_every_question_and_gates_like_the_official_run(tmp_path: Path) -> None:
    """Two images per prompt: every faithfulness question is asked once per image, an empty reply again (twice at
    most), and the gating discards the answers whose parent was not yes. With image_jpeg_quality: 95 the judge gets
    the official client's bytes."""
    builtin = get_benchmark_spec("arenat2ihard").yaml_path.parent
    bench = tmp_path / "benchmarks" / "arena_fixture"
    bench.mkdir(parents=True)
    (bench / "utils.py").write_text((builtin / "utils.py").read_text(encoding="utf-8"), encoding="utf-8")
    yaml_text = (builtin / "benchmark.yaml").read_text(encoding="utf-8")
    assert yaml_text.startswith("benchmark: arenat2ihard\n")
    yaml_text = yaml_text.replace("benchmark: arenat2ihard\n", "benchmark: arena_fixture\n", 1)
    start = yaml_text.index("dataset:\n")
    end = yaml_text.index("\n\n", start)
    assert "path: lmarena-ai/Arena-T2I-Hard" in yaml_text[start:end]
    local_data = "dataset:\n  path: json\n  split: train\n  kwargs:\n    data_files: data.jsonl"
    (bench / "benchmark.yaml").write_text(yaml_text[:start] + local_data + yaml_text[end:], encoding="utf-8")
    (bench / "data.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in _E2E_DOCS), encoding="utf-8")

    attempts: Counter[str] = Counter()

    def reply(body: dict[str, Any]) -> str:
        """Replies "" to the first two "Is there a cat?" (one per image) and "Yes" after, otherwise by _E2E_REPLIES."""
        _, user = body["messages"]
        _, text = user["content"]
        question = text["text"].split("\n\n[Question]\n", 1)[1]
        attempts[question] += 1
        if question == "Is there a cat?":
            return "" if attempts[question] <= 2 else "Yes"
        return _E2E_REPLIES[question]

    with chat_server(reply) as judge:
        # The official client's JPEG quality.
        judge_config = judge.write_judge_config(tmp_path / "judge.yaml", image_jpeg_quality=95)
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks="arena_fixture",
            images_per_prompt=2,
        )
        run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(bench.parent)})

    assert attempts == Counter(
        {
            "Is there a cat?": 4,  # "" for both images, then "Yes"
            "Is the cat orange?": 2,  # "Maybe.": a final -2
            "Is there a mat?": 2,
            "Is the cat on the mat?": 2,  # "yes", discarded: the mat is a no
            "Is the cat asleep?": 2,
            "Is there a dog?": 2,
            "Is there a ball?": 2,
            "Is the dog chasing the ball?": 2,  # "yes", discarded: the ball is irrelevant
            "Is the dog brown?": 6,  # "" three times per image: a -2
        }
    )
    systems = {hashlib.sha256(body["messages"][0]["content"].encode("utf-8")).hexdigest() for body in judge.bodies}
    assert systems == {_CHECK_SYSTEM_PROMPT_SHA256}
    assert {(body.get("temperature"), body.get("max_tokens")) for body in judge.bodies} == {(0.6, 32768)}
    eval_dir = tmp_path / "out" / "runs" / "dummy" / "none" / "arena_fixture" / "eval"
    rows = [json.loads(line) for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["answers"] for row in rows] == [[[1, -2, 0, -3, 1]] * 2, [[1, -1, -3, -2]] * 2]
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall_score"] == pytest.approx((2 / 5 + 1 / 4) / 2)
    assert (summary["num_scored"], summary["num_images"], summary["num_judge_requests"]) == (2, 4, 18)
    assert summary["answer_counts"] == {"yes": 6, "no": 2, "irrelevant": 2, "parse_failed": 4, "skipped": 4}
    assert (summary["num_judge_parse_failed"], summary["num_empty_replies"]) == (4, 2)
    gen = tmp_path / "out" / "runs" / "dummy" / "none" / "arena_fixture" / "gen"
    images = {hashlib.sha256(image_bytes(body["messages"][1]["content"][0])).hexdigest() for body in judge.bodies}
    assert images == {_official_jpeg_sha256(path) for path in gen.glob("*.png")}
