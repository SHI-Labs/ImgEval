"""Opt-in: what docs/benchmarks.md says about partial runs holds for the datasets the built-in benchmarks load.

The "Partial runs" table gives, per benchmark whose `overall_score` averages over categories, the smallest
`dataset_limit` that reaches every category. The numbers are positions in the dataset order, so they are checked
against the datasets themselves; and WISE's `overall_score` is `null` one document short of its number.

Needs the datasets in a local HF cache, like the other `benchmark_data` tests:
    IMG_EVAL_TEST_DATASET_DIR=/path/to/cache pytest -m benchmark_data
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from img_eval.benchmarks.functional import FunctionalBenchmarkPipeline
from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import DATASET_DIR, NEEDS_BENCHMARK_DATA, REPO_ROOT

pytestmark = NEEDS_BENCHMARK_DATA


def _docs(name: str, dataset_limit: int = -1) -> list[dict[str, Any]]:
    spec = get_benchmark_spec(name)
    pipeline = FunctionalBenchmarkPipeline(
        dataset_dir=str(Path(DATASET_DIR).resolve()), spec=spec, benchmark_args=dict(spec.benchmark_args),
        model_name="m", dataset_limit=dataset_limit, images_per_prompt=1, preferred_output_format="png",
    )
    return [entry.doc for entry in pipeline.load_dataset().metadata["doc_entries"]]


def _limit_reaching_all(docs: list[dict[str, Any]], key: str, among: Any = None) -> int:
    """The smallest dataset_limit whose documents include every value of ``key`` (of the docs ``among`` selects)."""
    first: dict[str, int] = {}
    for position, doc in enumerate(docs):
        if among is None or among(doc):
            first.setdefault(str(doc[key]).strip(), position)
    return max(first.values()) + 1


def _documented_numbers() -> dict[str, list[int]]:
    docs = (REPO_ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    section = docs[docs.index("### Partial runs") : docs.index("### Papers, code and datasets")]
    rows = re.findall(r"^\| `([a-z0-9]+)` \|[^|]*\|([^|]*)\|$", section, flags=re.M)
    return {name: [int(number.replace(",", "")) for number in re.findall(r"\d[\d,]*", cell)] for name, cell in rows}


def test_the_limits_in_the_docs_are_those_of_the_datasets() -> None:
    wise, imgedit, gedit = _docs("wise"), _docs("imgedit"), _docs("gedit")
    geneval, compbench, corebench, tiif = (_docs(name) for name in ("geneval", "t2icompbench", "t2icorebench",
                                                                      "tiifbench"))
    lpd = _docs("lpdbench", dataset_limit=1)
    assert all(lpd[0][f"{category}_questions"] for category in ("semantic", "spatial", "stylistic"))

    def basic(doc: dict[str, Any]) -> bool:
        return doc["suite"] == "basic"

    def english(doc: dict[str, Any]) -> bool:
        return doc["instruction_language"] == "en"

    assert _documented_numbers() == {
        "wise": [_limit_reaching_all(wise, "bucket"), len(wise)],
        "lpdbench": [1],
        "imgedit": [_limit_reaching_all(imgedit, "subset", among=basic), len(imgedit),
                    _limit_reaching_all(imgedit, "suite", among=lambda doc: doc["suite"] != "multiturn")],
        "gedit": [_limit_reaching_all(gedit, "instruction_language"), _limit_reaching_all(gedit, "task_type", english),
                  len(gedit), len({doc["task_type"] for doc in gedit})],
        "geneval": [_limit_reaching_all(geneval, "tag"), len(geneval)],
        "t2icompbench": [_limit_reaching_all(compbench, "category"), len(compbench)],
        "t2icorebench": [_limit_reaching_all(corebench, "task"), len(corebench)],
        "tiifbench": [_limit_reaching_all(tiif, "category"), len(tiif)],
    }


def test_wise_has_no_overall_score_until_the_limit_reaches_every_category() -> None:
    spec = get_benchmark_spec("wise")
    assert spec.process_results is not None and spec.aggregate_results is not None
    limit = _documented_numbers()["wise"][0]
    reply = "Consistency: 2\nRealism: 1\nAesthetic Quality: 0"

    def overall(dataset_limit: int) -> Any:
        rows = [spec.process_results(doc, results=[reply]) for doc in _docs("wise", dataset_limit)]
        return spec.aggregate_results(rows)["overall_score"]

    assert overall(limit - 1) is None
    assert overall(limit) == pytest.approx(0.8)
