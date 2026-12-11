"""T2I-CoReBench scores like the official evaluation with an open-weight judge (github.com/KlingTeam/T2I-CoReBench @
ebf7b7a, evaluate.py start_evaluation_qwen), the judge model and its decoding aside: the same messages, reply parsing,
re-asks for empty replies and per-dimension means, on the official data (2025-11-24 fixes included). The judge gets the
image file as it is.

The expected values were computed once with the official code (evaluate.py TEMPLATE and its post-processing).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import chat_server, image_bytes, run_cli, write_launch

_TEMPLATE_SHA256 = "96fffe37018d0b624deaef0d5905e7a491309ff47c336d41941ea484020f6e0d"  # evaluate.py:14-44, 1935 chars

# R-GR-013 ends with two newlines; the official request quotes the prompt as it is.
_R_GR_PROMPT = (
    "Each sample brews an elixir with the corresponding 'Resulting Magical Brew'. (Note: Lightning essence creates "
    "electric sparks above the surface)\n\n"
)


def _image(path: Path) -> Path:
    data = bytes((x * 7 + y * 13 + c * 50) % 256 for y in range(64) for x in range(64) for c in range(3))
    Image.frombytes("RGB", (64, 64), data).save(path)
    return path


def _doc(item_id: str, prompt: str, questions: list[str]) -> dict[str, Any]:
    return {
        "ID": item_id,
        "task": item_id[:4],
        "Prompt": prompt,
        "Checklist": [{"question": question, "tags": []} for question in questions],
    }


def test_t2icorebench_request_asks_what_evaluate_py_asks(tmp_path: Path) -> None:
    spec = get_benchmark_spec("t2icorebench")
    assert spec.process_request is not None
    doc = _doc("R-GR-013", _R_GR_PROMPT, ["Is there a cauldron bubbling on a stone hearth?", "Are there sparks?"])
    image = str(_image(tmp_path / "doc-000000-0.png"))
    requests = spec.process_request(doc, [image], benchmark_args=dict(spec.benchmark_args))

    assert len(requests) == 2
    for request, question in zip(requests, ["Is there a cauldron bubbling on a stone hearth?", "Are there sparks?"]):
        system, user = request["messages"]
        assert system["role"] == "system"
        assert hashlib.sha256(system["content"].encode("utf-8")).hexdigest() == _TEMPLATE_SHA256
        # The image, then the prompt as it is and the question.
        assert user["content"] == [
            {"type": "image_path", "image_path": image},
            {"type": "text", "text": f'Prompt: "{_R_GR_PROMPT}"\nQuestion: "{question}"'},
        ]
    # The decoding is img_eval's; benchmark_args set the official run's (temperature 0, max_tokens 512).
    official = spec.process_request(doc, [image], benchmark_args={"temperature": 0.0, "max_tokens": 512})[0]
    assert (official["temperature"], official["max_tokens"]) == (0.0, 512)


def test_t2icorebench_scores_like_evaluate_py() -> None:
    """Per dimension the official mean_score averages every image's score (images, not prompts); the paper's Overall
    averages the dimensions. A reply needs a lower-case whole-word yes/no; an image without one is left out."""
    spec = get_benchmark_spec("t2icorebench")
    assert spec.process_results is not None and spec.aggregate_results is not None
    docs_and_replies = [  # two images per prompt: the replies of image 0, then those of image 1
        (_doc("C-MI-001", "p1", ["q1", "q2", "q3"]), ["yes", "no", "yes", "Yes", "", "maybe"]),
        (_doc("C-MI-002", "p2", ["q1", "q2"]), ["no", "no", "yes", "no."]),
        (_doc("R-LR-001", "p3", ["q1", "q2"]), ['"yes"', "yes", "no", "Yes, it is."]),
    ]
    rows = [spec.process_results(doc, results=replies) for doc, replies in docs_and_replies]
    summary = spec.aggregate_results(rows)

    # evaluate.py's mean_score for these replies: C-MI images 2/3, (none), 0, 1/2; R-LR images 1, 0.
    assert summary["C-MI"] == 0.38888888888888884
    assert summary["R-LR"] == 0.5
    assert summary["overall_score"] == pytest.approx((0.38888888888888884 + 0.5) / 2)
    assert (summary["composition_mean_score"], summary["reasoning_mean_score"]) == (0.38888888888888884, 0.5)
    assert (summary["num_images"], summary["num_images_scored"]) == (6, 5)
    assert (summary["num_judge_parse_failed"], summary["num_invalid_answers"]) == (1, 3)  # "" / "Yes", "maybe", ...
    only_composition = spec.aggregate_results(rows[:2])
    assert only_composition["reasoning_mean_score"] is None


def test_t2icorebench_asks_again_for_empty_replies_like_evaluate_py(tmp_path: Path) -> None:
    """evaluate.py:211-223 asks again (up to 3 rounds in all) for a reply that came back empty, and only for those: a
    reply without "yes" or "no" keeps no score. Each image reaches the judge as its own file."""
    builtin = get_benchmark_spec("t2icorebench").yaml_path.parent
    bench = tmp_path / "benchmarks" / "core_fixture"
    bench.mkdir(parents=True)
    (bench / "utils.py").write_text((builtin / "utils.py").read_text(encoding="utf-8"), encoding="utf-8")
    yaml_text = (builtin / "benchmark.yaml").read_text(encoding="utf-8")
    assert yaml_text.startswith("benchmark: t2icorebench\n")
    yaml_text = yaml_text.replace("benchmark: t2icorebench\n", "benchmark: core_fixture\n", 1)
    start = yaml_text.index("dataset:\n")
    end = yaml_text.index("\n\n", start)
    assert "path: shi-labs/T2I-CoReBench" in yaml_text[start:end]
    (bench / "benchmark.yaml").write_text(yaml_text[:start] + "dataset:\n  path: data.jsonl" + yaml_text[end:],
                                          encoding="utf-8")
    docs = [
        _doc("C-MI-001", "A blue sky over a field.", ["Is the sky blue?", "Is there a field?"]),
        _doc("R-LR-001", "A cat and no dog.", ["Is there a cat?", "Is there a dog?"]),
    ]
    (bench / "data.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")

    attempts: Counter[str] = Counter()

    def reply(body: dict[str, Any]) -> str:
        """Replies "" the first time "Is the sky blue?" is asked and "Yes" (no score) to "Is there a dog?"."""
        _, text = body["messages"][-1]["content"]
        question = text["text"].rsplit('Question: "', 1)[1][:-1]
        attempts[question] += 1
        first_time = attempts[question] == 1
        return {"Is the sky blue?": "" if first_time else "yes", "Is there a dog?": "Yes"}.get(question, "no")

    with chat_server(reply) as judge:
        # The official scripts send each image file as it is.
        judge_config = judge.write_judge_config(tmp_path / "judge.yaml", image_jpeg_quality=None)
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks="core_fixture",
            images_per_prompt=1,
        )
        run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(bench.parent)})

    summary = json.loads(
        (tmp_path / "out" / "runs" / "dummy" / "none" / "core_fixture" / "eval" / "summary.json").read_text()
    )
    assert attempts == Counter(
        {"Is the sky blue?": 2, "Is there a field?": 1, "Is there a cat?": 1, "Is there a dog?": 1}
    )
    assert summary["C-MI"] == 0.5  # "yes" from retry, "no"
    assert summary["R-LR"] == 0.0  # "no", and "Yes" has no score
    assert (summary["num_judge_parse_failed"], summary["num_invalid_answers"]) == (0, 1)
    gen = tmp_path / "out" / "runs" / "dummy" / "none" / "core_fixture" / "gen"
    images = {hashlib.sha256(image_bytes(body["messages"][-1]["content"][0])).hexdigest() for body in judge.bodies}
    assert images == {hashlib.sha256(path.read_bytes()).hexdigest() for path in gen.glob("*.png")}
    assert len(images) == 2
