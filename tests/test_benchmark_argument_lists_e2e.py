"""``benchmark_args`` that name what to run: a single name, an empty list, an unknown name, no document.

A string stands for a list of one in every built-in hook that reads a list: ``benchmark_args: {suites: uge}`` selects
the ``uge`` suite (read character by character, "u", "g", "e", it would match no document). An empty list and a name
the benchmark does not have are errors that give the argument, the value and the valid names: neither means "all" in
one benchmark and "nothing" in another, and a misspelt name among valid ones does not shrink the run unnoticed. A run
without a single document is an error that names the arguments, not an empty run with exit status 0.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import REPO_ROOT, run_cli, write_launch

# (benchmark, argument, value, a doc it selects, a doc it leaves out)
_LIST_ARGUMENTS: list[tuple[str, str, str, dict[str, Any], dict[str, Any]]] = [
    ("imgedit", "suites", "uge",
     {"suite": "uge", "subset": "uge", "turn_prompts": ["p"], "source_image": "img"},
     {"suite": "basic", "subset": "add", "turn_prompts": ["p"], "source_image": "img"}),
    ("imgedit", "subsets", "add",
     {"suite": "basic", "subset": "add", "turn_prompts": ["p"], "source_image": "img"},
     {"suite": "basic", "subset": "remove", "turn_prompts": ["p"], "source_image": "img"}),
    ("wise", "categories", "culture", {"bucket": "CULTURE", "Prompt": "p"}, {"bucket": "TIME", "Prompt": "p"}),
    ("t2icorebench", "tasks", "C-MI", {"task": "C-MI", "Prompt": "p"}, {"task": "R-LR", "Prompt": "p"}),
    ("tiifbench", "dimensions", "text",
     {"dimension": "text", "level": "basic", "short_description": "s", "long_description": "l", "testmini": True},
     {"dimension": "style", "level": "basic", "short_description": "s", "long_description": "l", "testmini": True}),
    ("tiifbench", "levels", "basic",
     {"dimension": "text", "level": "basic", "short_description": "s", "long_description": "l", "testmini": True},
     {"dimension": "text", "level": "advanced", "short_description": "s", "long_description": "l", "testmini": True}),
    ("risebench", "subsets", "logical_reasoning",
     {"subset": "logical_reasoning", "prompt": "p", "source_image": "img"},
     {"subset": "causal_reasoning", "prompt": "p", "source_image": "img"}),
    ("gedit", "languages", "en",
     {"task_type": "color_alter", "instruction_language": "en", "instruction": "i", "source_image": "img"},
     {"task_type": "color_alter", "instruction_language": "cn", "instruction": "i", "source_image": "img"}),
    ("gedit", "task_types", "color_alter",
     {"task_type": "color_alter", "instruction_language": "en", "instruction": "i", "source_image": "img"},
     {"task_type": "style_change", "instruction_language": "en", "instruction": "i", "source_image": "img"}),
    ("arenat2ihard", "question_types", "aesthetics",
     {"prompt": "p", "questions": [{"id": 1, "question": "q", "depends_on": [], "type": "aesthetics"}]},
     {"prompt": "p", "questions": [{"id": 1, "question": "q", "depends_on": [], "type": "faithfulness"}]}),
]


_EACH_LIST_ARGUMENT = pytest.mark.parametrize(
    ("benchmark", "argument", "value", "selected", "left_out"),
    _LIST_ARGUMENTS,
    ids=[f"{benchmark}.{argument}" for benchmark, argument, *_ in _LIST_ARGUMENTS],
)


def _chosen(benchmark: str, doc: dict[str, Any], args: dict[str, Any]) -> list[Any]:
    """What the benchmark's hook keeps of ``doc`` under ``args``: its generation plan, [] when it is left out."""
    spec = get_benchmark_spec(benchmark)
    if benchmark == "arenat2ihard":  # the argument selects a doc's questions, not docs: one request per question
        assert spec.process_request is not None
        return spec.process_request(doc, ["image.png"], benchmark_args=args)
    return spec.doc_to_generation_plan(doc, benchmark_args=args)


@_EACH_LIST_ARGUMENT
def test_a_single_name_selects_like_a_list_of_one(
    benchmark: str, argument: str, value: str, selected: dict[str, Any], left_out: dict[str, Any]
) -> None:
    as_string, as_list = {argument: value}, {argument: [value]}
    assert _chosen(benchmark, selected, as_string) == _chosen(benchmark, selected, as_list) != []
    assert _chosen(benchmark, left_out, as_string) == _chosen(benchmark, left_out, as_list) == []
    # `null` is "not set", the same as leaving the argument out.
    assert _chosen(benchmark, selected, {argument: None}) == _chosen(benchmark, selected, {})


@_EACH_LIST_ARGUMENT
def test_an_empty_list_and_an_unknown_name_are_errors_that_list_the_valid_names(
    benchmark: str, argument: str, value: str, selected: dict[str, Any], left_out: dict[str, Any]
) -> None:
    for wrong in ([], [value, "no-such-name"], "no-such-name", ""):
        with pytest.raises(ValueError) as error:
            _chosen(benchmark, selected, {argument: wrong})
        message = str(error.value)
        assert message.startswith(f"{benchmark} benchmark_args.{argument} must be "), message
        assert f"got {wrong!r}" in message
        valid = ast.literal_eval(re.search(r"one or more of (\[.*?\])", message).group(1))
        assert value in valid and "no-such-name" not in valid
        assert ("(unknown: ['no-such-name'])" in message) == ("no-such-name" in wrong)
        with pytest.raises(ValueError):  # raised for the first document's plan: before any image is generated
            get_benchmark_spec(benchmark).doc_to_generation_plan(selected, benchmark_args={argument: wrong})


_TIIF_DOC = {"dimension": "text", "level": "basic", "short_description": "s", "long_description": "l",
             "testmini": True}
_SCIENCE_DOC = {"implicit_prompt": "i", "explicit_prompt": "e", "superficial_prompt": "s"}


@pytest.mark.parametrize(
    ("benchmark", "argument", "valid", "doc"),
    [
        ("tiifbench", "prompt_variant", ["short", "long", "both"], _TIIF_DOC),
        ("tiifbench", "subset", ["full", "testmini"], _TIIF_DOC),
        ("sciencet2i", "prompt_field", ["implicit_prompt", "explicit_prompt", "superficial_prompt"], _SCIENCE_DOC),
    ],
)
def test_an_unknown_name_of_a_single_valued_argument_is_an_error(
    benchmark: str, argument: str, valid: list[str], doc: dict[str, Any]
) -> None:
    for name in valid:
        assert _chosen(benchmark, doc, {argument: name}) != []
    assert _chosen(benchmark, doc, {argument: None}) == _chosen(benchmark, doc, {})
    for wrong in ("no-such-name", [], ["short", "long"]):
        with pytest.raises(ValueError) as error:
            _chosen(benchmark, doc, {argument: wrong})
        assert str(error.value) == f"{benchmark} benchmark_args.{argument} must be one of {valid}, got {wrong!r}"


def test_a_misspelt_name_among_valid_ones_fails_the_run_before_any_image(tmp_path: Path) -> None:
    """WISE as shipped, on three local rows: `categories: [culture, sciense]` used to run the culture rows alone."""
    source = REPO_ROOT / "src" / "img_eval" / "benchmarks" / "wise"
    bench = tmp_path / "benchmarks" / "wise_names"
    bench.mkdir(parents=True)
    shutil.copy(source / "utils.py", bench / "utils.py")
    yaml_text = (source / "benchmark.yaml").read_text(encoding="utf-8")
    yaml_text, renamed = re.subn(r"^benchmark: wise$", "benchmark: wise_names", yaml_text, flags=re.M)
    yaml_text, relocated = re.subn(
        r"^dataset:\n  path: \S+\n  split: \S+\n  kwargs:\n    revision: \S+\n",
        "dataset:\n  path: data.jsonl\n", yaml_text, flags=re.M,
    )
    assert renamed == relocated == 1, yaml_text
    (bench / "benchmark.yaml").write_text(yaml_text, encoding="utf-8")
    docs = [{"bucket": bucket, "Prompt": f"a {bucket} prompt", "Explanation": "e", "prompt_id": index}
            for index, bucket in enumerate(("CULTURE", "TIME", "PHYSICS"))]
    (bench / "data.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")
    profiles = tmp_path / "reward.yaml"
    profiles.write_text("dummy:\n  inference_backend: accelerate\n", encoding="utf-8")

    def run(categories: str, expect_success: bool):
        out = tmp_path / ("ok" if expect_success else "failed")
        out.mkdir()
        launch = write_launch(
            out, ["    reward_model_config:", "      backend: dummy", f"      config_path: {profiles}"],
            benchmarks="wise_names", images_per_prompt=1,
        )
        launch.write_text(launch.read_text(encoding="utf-8") + f"  benchmark_args:\n    categories: {categories}\n",
                          encoding="utf-8")
        environment = {"IMG_EVAL_BENCHMARK_PATHS": str(tmp_path / "benchmarks")}
        return run_cli(launch, environment, expect_success=expect_success), out / "out" / "runs" / "dummy" / "none"

    proc, bundles = run("[culture, sciense]", expect_success=False)
    assert proc.returncode == 1
    message = " ".join(proc.stderr.split())  # the log wraps long lines
    assert ("ValueError: wise benchmark_args.categories must be one or more of ['culture', 'space-time', 'science'], "
            "got ['culture', 'sciense'] (unknown: ['sciense'])") in message
    assert not list(bundles.glob("*/gen/*.png"))

    proc, bundles = run("[culture, science]", expect_success=True)
    assert sorted(path.name for path in bundles.glob("*/gen/*.png")) == ["doc-000000-0.png", "doc-000002-0.png"]


_UTILS = '''
def doc_to_generation_plan(doc, benchmark_args=None):
    kinds = (benchmark_args or {}).get("kinds")
    if kinds is not None and doc["kind"] not in ([kinds] if isinstance(kinds, str) else kinds):
        return []
    return [{"prompt": doc["prompt"]}]
'''


def _run(tmp_path: Path, launch_lines: list[str], dataset_limit: int = -1, expect_success: bool = True):
    bench = tmp_path / "benchmarks" / "kinds_bench"
    bench.mkdir(parents=True)
    (bench / "benchmark.yaml").write_text(
        "benchmark: kinds_bench\ndataset:\n  path: data.jsonl\n"
        "doc_to_generation_plan: !function utils.doc_to_generation_plan\n"
        "benchmark_args:\n  kinds: [a, b]\n  note: unchanged\n",
        encoding="utf-8",
    )
    (bench / "utils.py").write_text(_UTILS, encoding="utf-8")
    docs = [{"prompt": "a red apple", "kind": "a"}, {"prompt": "a blue car", "kind": "b"},
            {"prompt": "three balloons", "kind": "b"}]
    (bench / "data.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")
    profiles = tmp_path / "reward.yaml"
    profiles.write_text("dummy:\n  inference_backend: accelerate\n", encoding="utf-8")
    launch = write_launch(
        tmp_path, ["    reward_model_config:", "      backend: dummy", f"      config_path: {profiles}"],
        benchmarks="kinds_bench", images_per_prompt=1, dataset_limit=dataset_limit,
    )
    launch.write_text(launch.read_text(encoding="utf-8") + "".join(f"{line}\n" for line in launch_lines),
                      encoding="utf-8")
    proc = run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(tmp_path / "benchmarks")}, expect_success=expect_success)
    return proc, tmp_path / "out" / "runs" / "dummy" / "none" / "kinds_bench"


def test_arguments_that_select_no_document_fail_the_run_and_are_named(tmp_path: Path) -> None:
    proc, bundle = _run(tmp_path, ["  benchmark_args:", "    kinds: [c]"], expect_success=False)

    assert proc.returncode == 1
    message = " ".join(proc.stderr.split())  # the log wraps long lines
    assert "Benchmark 'kinds_bench' selects no document" in message
    assert "each of the 3 rows of its dataset with benchmark_args kinds=['c'] (the others are" in message
    assert "note=" not in message  # an argument left at the benchmark's default is not blamed
    assert not list(bundle.glob("gen/*.png")) and not (bundle / "eval_dummy" / "summary.json").exists()


def test_a_dataset_limit_of_zero_fails_the_run(tmp_path: Path) -> None:
    proc, bundle = _run(tmp_path, [], dataset_limit=0, expect_success=False)

    assert proc.returncode == 2  # rejected with the launch file, before anything runs
    assert "evaluation.dataset_limit: 0 selects no document" in " ".join(proc.stderr.split())
    assert not (bundle / "eval_dummy" / "summary.json").exists()


def test_a_single_name_in_the_launch_file_runs_the_documents_it_names(tmp_path: Path) -> None:
    _, bundle = _run(tmp_path, ["  benchmark_args:", "    kinds: b"])

    summary = json.loads((bundle / "eval_dummy" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["num_expected_samples"], summary["num_evaluated"]) == (2, 2)
    assert sorted(path.name for path in bundle.glob("gen/*.png")) == ["doc-000001-0.png", "doc-000002-0.png"]
