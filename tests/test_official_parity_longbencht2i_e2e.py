"""LongBench-T2I scores like the official evaluation (github.com/yczhou001/LongBench-T2I @ 332c11e: evaluate.py,
utils/evaluator.py, utils/prompt.py), the judge model and its decoding aside: the same prompt and score regex; an
attribute whose judge call failed is left out of its image; the written numbers are rounded as evaluate.py rounds them.

The expected values were computed once with the official code (evaluator_category_prompt, GemniEvaluator._extract_score
and evaluate.py's per-image and summary arithmetic, with the failing calls raising).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import chat_server, run_cli, write_launch

# evaluator_category_prompt.format(attribute_name="Object", attribute_description="A cat on a red sofa.")
_OFFICIAL_PROMPT_SHA256 = "3e6b795b050d9e0c6e6961dc29a13d9bb7d049ec4d49ef0f746023a11b034960"


def _doc() -> dict[str, Any]:
    return {
        "idx": 0,
        "prompt": "A cat on a red sofa.",
        "categories": [
            {"name": "Object", "description": "A cat on a red sofa."},
            {"name": "Background and Environment", "description": "A living room."},
            {"name": "Color and Tone", "description": "Warm red tones."},
        ],
    }


def test_longbench_request_asks_what_evaluate_py_asks() -> None:
    spec = get_benchmark_spec("longbencht2i")
    assert spec.process_request is not None
    requests = spec.process_request(_doc(), ["/gen/doc-000000-0.png"], benchmark_args=dict(spec.benchmark_args))

    assert len(requests) == 3
    (message,) = requests[0]["messages"]
    image, text = message["content"]  # [image, prompt] in one user turn, as GemniEvaluator.evaluate sends them
    assert (message["role"], image) == ("user", {"type": "image_path", "image_path": "/gen/doc-000000-0.png"})
    # Preserves template whitespace, newlines, and Markdown line breaks.
    assert len(text["text"]) == 1196
    assert hashlib.sha256(text["text"].encode("utf-8")).hexdigest() == _OFFICIAL_PROMPT_SHA256
    # The decoding is img_eval's; benchmark_args set the official run's (GenerateContentConfig(temperature=0.0)).
    official = spec.process_request(_doc(), ["/gen/doc-000000-0.png"], benchmark_args={"temperature": 0.0})[0]
    assert official["temperature"] == 0.0


# Per image, the replies for the three categories of _doc(); "" is a judge call that failed (no reply).
_REPLIES = [
    ["**Score**: 4", "**Score**: {5}", "Score - 3"],  # no score: counts 0, stays in the average
    ["**Score**: 2", "", "**score**: (3)"],  # the failed call is left out of the average
    ["", "", ""],  # every call failed: the image is left out
    ["**Score**: 5/5", "**Evaluation Summary**: fine\n**Score**: 1", "**Score:** 4"],
]
# What evaluate.py writes for these replies (eval_*.jsonl summary records).
_OFFICIAL_SUMMARY = {"samples_evaluated": 3, "overall_average": 2.5, "highest_average": 3.0, "lowest_average": 2.0}
_OFFICIAL_PER_DIMENSION = {
    "Object": {
        "samples_evaluated": 3,
        "average_score": 3.67,
        "highest_score": 5,
        "lowest_score": 2,
        "variance": 2.33,
        "std_dev": 1.53,
    },
    "Background and Environment": {
        "samples_evaluated": 2,
        "average_score": 3.0,
        "highest_score": 5,
        "lowest_score": 1,
        "variance": 8,
        "std_dev": 2.83,
    },
    "Color and Tone": {
        "samples_evaluated": 1,
        "average_score": 3.0,
        "highest_score": 3,
        "lowest_score": 3,
        "variance": 0.0,
        "std_dev": 0.0,
    },
}


def test_longbench_scores_and_rounding_are_the_official_evaluate_py() -> None:
    spec = get_benchmark_spec("longbencht2i")
    assert spec.process_results is not None and spec.aggregate_results is not None
    rows = [spec.process_results(_doc(), results=replies) for replies in _REPLIES]

    assert [row["overall_score"] for row in rows] == [3.0, 2.5, None, 2.0]
    summary = spec.aggregate_results(rows)
    assert summary["overall_score"] == pytest.approx(2.5)  # unrounded
    assert {key: summary[key] for key in ("overall_average", "highest_average", "lowest_average")} == {
        key: _OFFICIAL_SUMMARY[key] for key in ("overall_average", "highest_average", "lowest_average")
    }
    assert summary["num_scored"] == _OFFICIAL_SUMMARY["samples_evaluated"]
    assert summary["per_dimension_summary"] == _OFFICIAL_PER_DIMENSION
    # Failed calls (one, then all three of an image) and unparsed replies ("Score - 3", "**Score:** 4") are counted.
    assert (summary["num_judge_parse_failed"], summary["num_images_without_scores"]) == (4, 1)
    assert summary["num_unparsed_scores"] == 2


def _failing_judge(body: dict[str, Any]) -> str | int:
    """Fails (HTTP 500) the request about "A living room." and every request of the dog image; else scores 4."""
    text = body["messages"][-1]["content"][-1]["text"]
    description = re.search(r"\*\*Attribute Description\*\*: *\n(.*)\n\n>", text, flags=re.S)
    assert description is not None
    if description.group(1) in ("A living room.", "A dog.", "A park.", "Bright green."):
        return 500
    return "**Evaluation Summary**: ok.\n**Score**: 4"


def test_longbench_leaves_out_attributes_whose_judge_call_failed(tmp_path: Path) -> None:
    """evaluate.py:160-161 catches a failed judge call and excludes the attribute from the image average."""
    builtin = get_benchmark_spec("longbencht2i").yaml_path.parent
    bench = tmp_path / "benchmarks" / "longbench_fixture"
    bench.mkdir(parents=True)
    (bench / "utils.py").write_text((builtin / "utils.py").read_text(encoding="utf-8"), encoding="utf-8")
    yaml_text = (builtin / "benchmark.yaml").read_text(encoding="utf-8")
    revision = get_benchmark_spec("longbencht2i").dataset.kwargs["revision"]
    hf_dataset = f"dataset:\n  path: shi-labs/LongBench-T2I\n  split: test\n  kwargs:\n    revision: {revision}\n"
    assert yaml_text.startswith("benchmark: longbencht2i\n") and hf_dataset in yaml_text
    yaml_text = yaml_text.replace("benchmark: longbencht2i\n", "benchmark: longbench_fixture\n", 1).replace(
        hf_dataset, "dataset:\n  path: json\n  split: train\n  kwargs:\n    data_files: data.jsonl\n"
    )
    (bench / "benchmark.yaml").write_text(yaml_text, encoding="utf-8")
    dog = {
        "idx": 1,
        "prompt": "A dog in a park.",
        "categories": [
            {"name": "Object", "description": "A dog."},
            {"name": "Background and Environment", "description": "A park."},
            {"name": "Color and Tone", "description": "Bright green."},
        ],
    }
    (bench / "data.jsonl").write_text(json.dumps(_doc()) + "\n" + json.dumps(dog) + "\n", encoding="utf-8")

    with chat_server(_failing_judge) as judge:
        judge_config = judge.write_judge_config(tmp_path / "judge.yaml")
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks="longbench_fixture",
            images_per_prompt=1,
        )
        run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(bench.parent)})

    summary = json.loads(
        (tmp_path / "out" / "runs" / "dummy" / "none" / "longbench_fixture" / "eval" / "summary.json").read_text()
    )
    assert summary["overall_score"] == 4.0  # the cat image: 4 and 4 over 2 attributes
    assert (summary["num_scored"], summary["num_images_without_scores"]) == (1, 1)
    assert summary["num_judge_parse_failed"] == 4
    assert summary["overall_average"] == 4.0
