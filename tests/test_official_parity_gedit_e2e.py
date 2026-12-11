"""GEdit-Bench scores like the official evaluation in Step1X-Edit (github.com/stepfun-ai/Step1X-Edit @ 4cca05d,
GEdit-Bench/): the same VIEScore questions, reply parsing, re-asking and calculate_statistics.py averages. The judge,
its decoding and image handling are img_eval's choice and are not checked here.

The expected values were computed once with the official code: VIEScore's prompts, VIEScore.evaluate for the replies,
calculate_statistics.analyze_scores for the averages.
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
from tests.golden_support import chat_server, gradient_image, run_cli, write_launch

# The instruction as the dataset has it (doc 1123 of shi-labs/GEdit, trailing space included): sent unstripped.
_INSTRUCTION = 'Remove "秘制麻麻鱼" '
# VIEScore's SC prompt for _INSTRUCTION (1514 characters) and its PQ prompt (1184), as SHA-256.
_OFFICIAL_SC_SHA256 = "ebb73e582a13b0abb74212e1c087bb4333a3e546f8118777f402cf52a602a125"
_OFFICIAL_PQ_SHA256 = "2473ff2c7406e06545c5c039ceb039ff2604ebacf150868a48f0bf07c9e733b0"


def test_gedit_asks_the_official_viescore_questions(tmp_path: Path) -> None:
    spec = get_benchmark_spec("gedit")
    assert spec.process_request is not None
    edited = tmp_path / "doc-001123-0.png"
    gradient_image((64, 48)).save(edited)
    doc = {"instruction": _INSTRUCTION, "source_image": gradient_image((90, 60))}

    sc, pq = spec.process_request(doc, [str(edited)], benchmark_args=dict(spec.benchmark_args))

    # viescore/__init__.py:64-68: SC asks about the source and the edited image, PQ about the edited image alone.
    (sc_message,) = sc["messages"]
    sc_text, source_part, edited_part = sc_message["content"]
    assert sc_message["role"] == "user" and sc_text["type"] == "text"
    assert hashlib.sha256(sc_text["text"].encode("utf-8")).hexdigest() == _OFFICIAL_SC_SHA256
    assert source_part == {"type": "image", "image": doc["source_image"]}
    assert edited_part == {"type": "image_path", "image_path": str(edited)}
    pq_text, pq_edited = pq["messages"][0]["content"]
    assert hashlib.sha256(pq_text["text"].encode("utf-8")).hexdigest() == _OFFICIAL_PQ_SHA256
    assert pq_edited == edited_part


# (SC reply, PQ reply, official (SC, PQ, overall) or None where VIEScore.evaluate asks again or raises)
_OFFICIAL_EVALUATIONS = [
    ('{\n"score" : [9, 4],\n"reasoning" : "fine"\n}', '{"score": [8, 8]}', (4, 8, 32**0.5)),
    ('```json\n{\n"score" : [7, 6],\n"reasoning" : "a\nb"\n}\n```', "score = [8, 9]", (6, 8, 48**0.5)),
    # VIEScore wraps a single score and checks no range.
    ('{"score": 7, "reasoning": "scalar"}', "[6, 7]", (7, 6, 42**0.5)),
    ('{"score": [8, 12], "reasoning": "out of range"}', "7", (8, 7, 56**0.5)),
    ("[11, 3]", '{"score": [5, 5]}', (3, 5, 15**0.5)),
    # The smallest of all the scores.
    ('{"score": [7, 8, 2], "reasoning": "three"}', '{"score": [10.0, 9.5]}', (2, 9.5, 19**0.5)),
    ('||V^=^V||{"score": [6, 4], "reasoning": "delimited"}||V^=^V||', '{"score": [3, 9]}', (4, 3, 12**0.5)),
    ("{score: 5, reasoning: fixed}", '{"score": [8, 8]}', (5, 8, 40**0.5)),  # fix_json
    ('{"score": [7, 8], "reasoning": "unterminated', '{"score": [8, 8]}', (7, 8, 56**0.5)),
    (" 10 ", '{"score": [0, 4]}', (10, 0, 0.0)),
    ("I cannot evaluate these images.", '{"score": [8, 8]}', None),
    ('{"score": [-1, 3]}', '{"score": [8, 8]}', None),
    ('{"score": ["N/A", 3]}', '{"score": [8, 8]}', None),
    ('{"score": []}', '{"score": [8, 8]}', None),
    ('{"reasoning": "no score"}', '{"score": [8, 8]}', None),
    ("[1..0, 2]", '{"score": [8, 8]}', None),
]


def test_gedit_reply_parsing_is_the_official_viescore() -> None:
    spec = get_benchmark_spec("gedit")
    assert spec.process_results is not None
    doc = {"task_type": "color_alter", "instruction_language": "en", "Intersection_exist": True}
    mismatches = []
    for sc_reply, pq_reply, official in _OFFICIAL_EVALUATIONS:
        row = spec.process_results(doc, results=[sc_reply, pq_reply])
        if official is None:
            agrees = row["overall_score"] is None and row["num_parse_failed"] >= 1
        else:
            got = (row["sc_score"], row["pq_score"], row["overall_score"], row["num_parse_failed"])
            agrees = None not in got and got == pytest.approx((*official, 0))
        if not agrees:
            mismatches.append((sc_reply, pq_reply, row["sc_score"], row["pq_score"], row["overall_score"]))
    assert mismatches == []


# The E2E fixture: (key, task_type, language, Intersection_exist, instruction)
_DOCS = [
    ("k0", "color_alter", "en", True, "Make the car red"),
    ("k1", "color_alter", "en", False, "Make the sky green"),  # unusable the first time, scored when asked again
    ("k2", "style_change", "en", False, "Turn it into a sketch"),  # never usable: left out
    ("k3", "color_alter", "cn", True, "把车变成红色"),
    ("k4", "style_change", "en", True, "Make it look like a watercolor"),
    ("k5", "style_change", "cn", False, "变成油画"),
]
_SC_REPLIES = {
    "Make the car red": '{\n"score" : [8, 9],\n"reasoning" : "fine"\n}',
    "Make the sky green": '{\n"score" : [5, 7],\n"reasoning" : "second time"\n}',
    "Turn it into a sketch": "I cannot evaluate these images.",
    "把车变成红色": '{\n"score" : [4, 4],\n"reasoning" : "fine"\n}',
    "Make it look like a watercolor": "[9, 7]",
    "变成油画": '{"score": 10, "reasoning": "scalar"}',
}
_PQ_REPLY = '{\n"score" : [6, 8],\n"reasoning" : "fine"\n}'


def _fixture_benchmark(tmp_path: Path) -> Path:
    """The built-in gedit hooks and benchmark.yaml over a local copy of _DOCS (Dataset.save_to_disk)."""
    import datasets

    builtin = get_benchmark_spec("gedit").yaml_path.parent
    bench = tmp_path / "benchmarks" / "gedit_fixture"
    bench.mkdir(parents=True)
    (bench / "utils.py").write_text((builtin / "utils.py").read_text(encoding="utf-8"), encoding="utf-8")
    yaml_text = (builtin / "benchmark.yaml").read_text(encoding="utf-8")
    assert yaml_text.startswith("benchmark: gedit\n") and "  path: shi-labs/GEdit\n" in yaml_text
    yaml_text = yaml_text.replace("benchmark: gedit\n", "benchmark: gedit_fixture\n", 1)
    (bench / "benchmark.yaml").write_text(yaml_text.replace("  path: shi-labs/GEdit\n", "  path: data\n"), "utf-8")
    rows = [
        {
            "task_type": task,
            "key": key,
            "instruction": instruction,
            "instruction_language": language,
            "source_image": gradient_image((96 + 16 * i, 64), "RGBA" if i % 2 else "RGB"),
            "Intersection_exist": intersection,
        }
        for i, (key, task, language, intersection, instruction) in enumerate(_DOCS)
    ]
    features = datasets.Features(
        {
            "task_type": datasets.Value("string"),
            "key": datasets.Value("string"),
            "instruction": datasets.Value("string"),
            "instruction_language": datasets.Value("string"),
            "source_image": datasets.Image(),
            "Intersection_exist": datasets.Value("bool"),
        }
    )
    datasets.DatasetDict({"test": datasets.Dataset.from_list(rows, features=features)}).save_to_disk(bench / "data")
    return bench


def test_gedit_asks_again_once_and_averages_gedit_bench_en_like_the_official_scripts(tmp_path: Path) -> None:
    """VIEScore.evaluate asks for SC and PQ again when one does not parse, and then guesses a random score: here one
    doc is scored the second time and one is left out (num_unscored). The headline is GEdit-Bench-EN's O score,
    averaged per task type as calculate_statistics.py does and printed with 3 decimals."""
    bench = _fixture_benchmark(tmp_path)
    sc_attempts: Counter[str] = Counter()

    def reply(body: dict[str, Any]) -> str:
        texts = [part["text"] for part in body["messages"][0]["content"] if part["type"] == "text"]
        match = re.search(r"Editing instruction: (.*)\n", texts[0])
        if match is None:
            return _PQ_REPLY
        instruction = match.group(1)
        sc_attempts[instruction] += 1
        if instruction == "Make the sky green" and sc_attempts[instruction] == 1:
            return "Sorry, I am not sure."
        return _SC_REPLIES[instruction]

    with chat_server(reply) as judge:
        judge_config = judge.write_judge_config(tmp_path / "judge.yaml")
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks="gedit_fixture",
            images_per_prompt=1,
        )
        run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(bench.parent)})

    eval_dir = tmp_path / "out" / "runs" / "dummy" / "none" / "gedit_fixture" / "eval"
    summary = json.loads((eval_dir / "summary.json").read_text())
    # calculate_statistics.analyze_scores on the same replies: EN SC/PQ/O 6.750/6.000/6.342, intersection O 6.704;
    # CN 7.000/6.000/6.322, intersection O 4.899.
    assert (summary["overall_score"], summary["sc_score"], summary["pq_score"]) == (6.342, 6.75, 6.0)
    assert summary["headline_language"] == "en"
    english, chinese = summary["language_scores"]["en"], summary["language_scores"]["cn"]
    assert english["intersection"]["overall_score"] == 6.704
    assert (chinese["sc_score"], chinese["pq_score"], chinese["overall_score"]) == (7.0, 6.0, 6.322)
    assert chinese["intersection"]["overall_score"] == 4.899
    assert english["task_type_scores"]["style_change"]["num_scored"] == 1  # "Turn it into a sketch" left out
    assert (summary["num_scored"], summary["num_unscored"], summary["num_judge_parse_failed"]) == (5, 1, 1)
    # Asked twice: the doc unusable the first time and the one never usable; both of their requests each time.
    asked_twice = {"Make the sky green", "Turn it into a sketch"}
    assert sc_attempts == Counter({instruction: 2 if instruction in asked_twice else 1 for *_, instruction in _DOCS})
    pq_requests = [body for body in judge.bodies if len(body["messages"][0]["content"]) == 2]
    assert len(pq_requests) == len(_DOCS) + 2
    # On the wire: the VIEScore text, then the source and edited images.
    sc_request = next(body for body in judge.bodies if len(body["messages"][0]["content"]) == 3)
    assert [part["type"] for part in sc_request["messages"][0]["content"]] == ["text", "image_url", "image_url"]
