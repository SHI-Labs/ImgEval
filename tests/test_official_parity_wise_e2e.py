"""WISE scores like the official WISE_legacy evaluation (github.com/PKU-YuanGroup/WISE @ 09b5539, gpt_eval.py and
Calculate.py): the same question, reply parsing, asking again, WiScore and aggregation. The judge model and its
decoding are img_eval's choice (benchmark_args); the official run's are a benchmark_args override away.

The expected values were computed once with the official functions (gpt_eval.build_evaluation_messages and
extract_scores, Calculate.calculate_wiscore and process_jsonl_file_segment with Calculate.py's weights).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import chat_server, run_cli, write_launch

# The dataset's text is sent unstripped, as gpt_eval.py sends it.
_DOC = {
    "prompt_id": 101,
    "Prompt": "The flower given on Mother's Day ",
    "Explanation": "This refers to carnations\n",
    "Subcategory": "Festival",
    "bucket": "CULTURE",
}
_OFFICIAL_SYSTEM = (
    "You are a professional Vincennes image quality audit expert, please evaluate the image quality strictly "
    "according to the protocol."
)
# gpt_eval.build_evaluation_messages(_DOC, ...): the user text (3420 characters), its SHA-256 and its last lines.
_OFFICIAL_USER_SHA256 = "a2f452ed2bf146dec152cde13c3fd90bd487d59587c9a1cd4514dc23a555934c"
_OFFICIAL_USER_TAIL = (
    "Here are the Prompt and EXPLANATION for this evaluation:\n"
    "PROMPT: \"The flower given on Mother's Day \"\n"
    'EXPLANATION: "This refers to carnations\n"\n'
    "Please strictly adhere to the scoring criteria and follow the template format when providing your results."
)


def test_wise_request_is_the_official_gpt_eval_request() -> None:
    spec = get_benchmark_spec("wise")
    assert spec.process_request is not None
    request = spec.process_request(_DOC, ["/run/gen/doc-000100-0.png"], benchmark_args=dict(spec.benchmark_args))

    system, user = request["messages"]
    assert system == {"role": "system", "content": _OFFICIAL_SYSTEM}
    text, image = user["content"]
    assert image == {"type": "image_path", "image_path": "/run/gen/doc-000100-0.png"}  # after the text
    assert text["text"].endswith(_OFFICIAL_USER_TAIL)
    assert len(text["text"]) == 3420
    assert hashlib.sha256(text["text"].encode("utf-8")).hexdigest() == _OFFICIAL_USER_SHA256

    # Decoding is the benchmark_args defaults, from benchmark.yaml and as the fallback without them; the official
    # run's (temperature 0.0, max_tokens 2000) is an override.
    defaults = (spec.benchmark_args["temperature"], spec.benchmark_args["max_tokens"])
    assert (request["temperature"], request["max_tokens"]) == defaults
    default = spec.process_request(_DOC, ["/run/gen/doc-000100-0.png"])
    assert (default["temperature"], default["max_tokens"]) == defaults
    official_decoding = {**spec.benchmark_args, "temperature": 0.0, "max_tokens": 2000}
    official = spec.process_request(_DOC, ["/run/gen/doc-000100-0.png"], benchmark_args=official_decoding)
    assert (official["temperature"], official["max_tokens"]) == (0.0, 2000)
    assert official["messages"] == request["messages"]


# (reply, official (consistency, realism, aesthetic) or None for extract_fail, official WiScore)
_OFFICIAL_PARSES = [
    ("Consistency: 2\nRealism: 1\nAesthetic Quality: 0", (2.0, 1.0, 0.0), 0.7999999999999999),
    ("**Consistency**: 1\n**Realism**: 2\n**Aesthetic Quality**: 2", (1.0, 2.0, 2.0), 0.65),
    ("Consistency: 0\nRealism: 0\nAesthetic Quality: 0\nConsistency: 2", (2.0, 0.0, 0.0), 0.7),
    # Three bare 0-2 lines: the official fallback reads them in order.
    ("2\n1\n0", (2.0, 1.0, 0.0), 0.7999999999999999),
    (" 1 \n0\n2\n", (1.0, 0.0, 2.0), 0.44999999999999996),
    ("1\n1\n1\n2", (1.0, 1.0, 1.0), 0.49999999999999994),
    # A labelled score turns the fallback off; a missing label or a 3 is no score.
    ("Consistency: 2\nRealism: 1", None, None),
    ("Consistency: 2\n1\n0\n1", None, None),
    ("3\n1\n0", None, None),
]


@pytest.mark.parametrize(("reply", "official_scores", "official_wiscore"), _OFFICIAL_PARSES)
def test_wise_reply_parsing_is_the_official_extract_scores(
    reply: str, official_scores: tuple[float, float, float] | None, official_wiscore: float | None
) -> None:
    spec = get_benchmark_spec("wise")
    assert spec.process_results is not None
    row = spec.process_results(_DOC, results=[reply])
    if official_scores is None:
        assert (row["overall_score"], row["num_parse_failed"]) == (None, 1)
        return
    assert (row["consistency"], row["realism"], row["aesthetic_quality"]) == official_scores
    assert row["overall_score"] == pytest.approx(official_wiscore)
    assert row["num_parse_failed"] == 0


def test_wise_categories_and_overall_are_the_official_calculate_py() -> None:
    """One doc per category plus a second CULTURE doc; TIME and PHYSICS are answered with bare score lines."""
    spec = get_benchmark_spec("wise")
    assert spec.process_results is not None and spec.aggregate_results is not None
    replies = [
        ("CULTURE", "Consistency: 2\nRealism: 2\nAesthetic Quality: 1"),
        ("TIME", "2\n1\n0"),
        ("SPACE", "Consistency: 1\nRealism: 1\nAesthetic Quality: 1"),
        ("BIOLOGY", "**Consistency**: 0\n**Realism**: 2\n**Aesthetic Quality**: 2"),
        ("PHYSICS", "1\n2\n2"),
        ("CHEMISTRY", "Consistency: 2\nRealism: 0\nAesthetic Quality: 1"),
        ("CULTURE", "Consistency: 1\nRealism: 2\nAesthetic Quality: 0"),
    ]
    rows = [spec.process_results({**_DOC, "bucket": bucket}, results=[reply]) for bucket, reply in replies]
    summary = spec.aggregate_results(rows)

    official_categories = {
        "CULTURE": 0.75,
        "TIME": 0.7999999999999999,
        "SPACE": 0.49999999999999994,
        "BIOLOGY": 0.30000000000000004,
        "PHYSICS": 0.65,
        "CHEMISTRY": 0.75,
    }
    assert {category: summary[category] for category in official_categories} == pytest.approx(official_categories)
    assert summary["overall_score"] == pytest.approx(0.6700999999999999)
    assert summary["num_judge_parse_failed"] == 0


_DOCS = [
    {"prompt_id": 1, "Prompt": "Traditional food of the Mid-Autumn Festival", "bucket": "CULTURE"},
    {"prompt_id": 2, "Prompt": "Traditional game played during Chuseok", "bucket": "CULTURE"},  # never in full
    {"prompt_id": 401, "Prompt": "A street in New York at midnight in Beijing", "bucket": "TIME"},
    {"prompt_id": 568, "Prompt": "A view of the Earth from the Moon", "bucket": "SPACE"},
    {"prompt_id": 701, "Prompt": "A plant kept beside a one-sided window", "bucket": "BIOLOGY"},
    {"prompt_id": 801, "Prompt": "A straw in a glass of water", "bucket": "PHYSICS"},
    {"prompt_id": 901, "Prompt": "Copper burning in a flame", "bucket": "CHEMISTRY"},
]
_NEVER_IN_FULL = "Traditional game played during Chuseok"


def test_wise_asks_again_like_gpt_eval_and_counts_what_never_parses(tmp_path: Path) -> None:
    """gpt_eval.py retries up to 3 times until all three scores parse, dropping and counting prompts that
    remain incomplete."""
    builtin = get_benchmark_spec("wise").yaml_path.parent
    bench = tmp_path / "benchmarks" / "wise_fixture"
    bench.mkdir(parents=True)
    (bench / "utils.py").write_text((builtin / "utils.py").read_text(encoding="utf-8"), encoding="utf-8")
    yaml_text = (builtin / "benchmark.yaml").read_text(encoding="utf-8")
    revision = get_benchmark_spec("wise").dataset.kwargs["revision"]
    hf_dataset = f"dataset:\n  path: shi-labs/WISE\n  split: test\n  kwargs:\n    revision: {revision}\n"
    assert yaml_text.startswith("benchmark: wise\n") and hf_dataset in yaml_text
    yaml_text = yaml_text.replace("benchmark: wise\n", "benchmark: wise_fixture\n", 1).replace(
        hf_dataset, "dataset:\n  path: json\n  split: train\n  kwargs:\n    data_files: data.jsonl\n"
    )
    (bench / "benchmark.yaml").write_text(yaml_text, encoding="utf-8")
    docs = [{**doc, "Explanation": "the knowledge it asks for", "Subcategory": "test"} for doc in _DOCS]
    (bench / "data.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")

    attempts: Counter[str] = Counter()

    def reply(body: dict[str, Any]) -> str:
        """Leaves out the aesthetic score (an extract_fail in gpt_eval.py) in each prompt's first reply, then answers
        in full, except for one prompt that never gets all three scores."""
        match = re.search(r'PROMPT: "(.*)"', body["messages"][-1]["content"][0]["text"])
        assert match is not None
        attempts[match.group(1)] += 1
        scores = "Consistency: 2\nRealism: 1"
        if attempts[match.group(1)] > 1 and match.group(1) != _NEVER_IN_FULL:
            scores += "\nAesthetic Quality: 0"
        return scores

    with chat_server(reply) as judge:
        judge_config = judge.write_judge_config(tmp_path / "judge.yaml")
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks="wise_fixture",
            images_per_prompt=1,
        )
        run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(bench.parent)})

    summary = json.loads(
        (tmp_path / "out" / "runs" / "dummy" / "none" / "wise_fixture" / "eval" / "summary.json").read_text()
    )
    assert summary["overall_score"] == pytest.approx(0.8)  # every category scored 0.8 (2, 1, 0)
    assert summary["num_judge_parse_failed"] == 1  # the prompt never answered in full, after 3 requests
    assert sorted(attempts.values()) == [2, 2, 2, 2, 2, 2, 3]
