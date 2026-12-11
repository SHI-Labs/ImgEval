"""Opt-in: the names a built-in benchmark's arguments accept are the names its dataset has.

An argument that selects documents (`suites`, `categories`, `tasks`, ...) rejects a name that is not among the valid
names its hook lists. The lists are written in the hooks, so they are checked here against the datasets the
benchmarks pin: every valid name selects documents, and every document is selected by exactly one of them.

Needs the datasets in a local HF cache, like the other `benchmark_data` tests:
    IMG_EVAL_TEST_DATASET_DIR=/path/to/cache pytest -m benchmark_data
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import pytest

from img_eval.benchmarks.functional import FunctionalBenchmarkPipeline
from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import DATASET_DIR, NEEDS_BENCHMARK_DATA

pytestmark = NEEDS_BENCHMARK_DATA

# The arguments that select documents by name, per benchmark.
_ARGUMENTS = {
    "imgedit": ["suites", "subsets"],
    "wise": ["categories"],
    "t2icorebench": ["tasks"],
    "tiifbench": ["dimensions", "levels"],
    "risebench": ["subsets"],
    "gedit": ["task_types", "languages"],
}


def _docs(name: str) -> list[dict[str, Any]]:
    """Every document of a default run: the benchmark's own arguments select them all."""
    spec = get_benchmark_spec(name)
    pipeline = FunctionalBenchmarkPipeline(
        dataset_dir=str(Path(DATASET_DIR).resolve()), spec=spec, benchmark_args=dict(spec.benchmark_args),
        model_name="m", dataset_limit=-1, images_per_prompt=1, preferred_output_format="png",
    )
    return [entry.doc for entry in pipeline.load_dataset().metadata["doc_entries"]]


def _valid_names(error: pytest.ExceptionInfo[ValueError]) -> list[str]:
    """The valid names an argument's error lists."""
    return ast.literal_eval(re.search(r"one or more of (\[.*?\])", str(error.value)).group(1))


@pytest.mark.parametrize("benchmark", list(_ARGUMENTS))
def test_the_valid_names_of_an_argument_are_those_of_the_dataset(benchmark: str) -> None:
    select = get_benchmark_spec(benchmark).doc_to_generation_plan
    docs = _docs(benchmark)
    for argument in _ARGUMENTS[benchmark]:
        with pytest.raises(ValueError) as error:
            select(docs[0], benchmark_args={argument: []})
        selected = {
            name: sum(1 for doc in docs if select(doc, benchmark_args={argument: name}))
            for name in _valid_names(error)
        }
        assert all(selected.values()), f"{benchmark}.{argument}: a valid name selects no document: {selected}"
        assert sum(selected.values()) == len(docs), f"{benchmark}.{argument}: a document has none of the valid names"


def test_the_question_types_of_arena_t2i_hard_are_those_of_the_dataset() -> None:
    request = get_benchmark_spec("arenat2ihard").process_request
    assert request is not None
    docs = _docs("arenat2ihard")
    with pytest.raises(ValueError) as error:
        request(docs[0], ["image.png"], benchmark_args={"question_types": []})
    asked = {name: sum(len(request(doc, ["image.png"], benchmark_args={"question_types": name})) for doc in docs)
             for name in _valid_names(error)}
    everything = sum(len(request(doc, ["image.png"], benchmark_args={"question_types": "all"})) for doc in docs)
    assert all(asked.values()) and sum(asked.values()) == everything, asked


def test_the_prompt_fields_of_science_t2i_are_columns_of_the_dataset() -> None:
    plan = get_benchmark_spec("sciencet2i").doc_to_generation_plan
    docs = _docs("sciencet2i")
    with pytest.raises(ValueError) as error:
        plan(docs[0], benchmark_args={"prompt_field": "no-such-column"})
    fields = ast.literal_eval(re.search(r"one of (\[.*?\])", str(error.value)).group(1))
    assert len(fields) == 3
    for field in fields:
        for doc in docs:
            assert plan(doc, benchmark_args={"prompt_field": field}) == [{"prompt": doc[field].strip()}]
