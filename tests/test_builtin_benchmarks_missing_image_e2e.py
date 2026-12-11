"""Opt-in: every built-in benchmark copes with a missing image, and all treat it the same way.

Three documents of each benchmark's real dataset are generated with a model whose provider refuses the first image of
the third one. Each benchmark must finish, count the missing image in its summary, and give exactly the scores of a
run over the first two documents: a document with a missing image is left out, it does not count as zero.

Needs the datasets in a local HF cache, like the other `benchmark_data` tests:
    IMG_EVAL_TEST_DATASET_DIR=/path/to/cache pytest -m benchmark_data
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import DATASET_DIR, NEEDS_BENCHMARK_DATA, builtin_benchmarks, fake_judge_server, run_cli

pytestmark = NEEDS_BENCHMARK_DATA

_REFUSING_MODEL = '''
import os

from img_eval.inference.base import Refusal
from img_eval.models.dummy import DummyModel


class RefusingModel(DummyModel):
    def generate(self, requests):
        outputs = super().generate(requests)
        refused_doc = os.environ.get("REFUSE_DOC", "")
        for position, request in enumerate(requests):
            first_image = "_p" not in request.prompt_id or request.prompt_id.endswith("_p00")
            if refused_doc and request.metadata["doc_index"] == int(refused_doc) and first_image:
                outputs[position] = Refusal("NO_IMAGE")
        return outputs
'''


def _summaries(
    root: Path, benchmarks: list[str], evaluator_lines: list[str], dataset_limit: int, refuse_doc: str
) -> dict[str, dict[str, Any]]:
    root.mkdir(parents=True)
    (root / "refusing_model.py").write_text(_REFUSING_MODEL, encoding="utf-8")
    launch = root / "launch.yaml"
    launch.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: refusing",
                "  model_path: none",
                "  adapter: refusing_model:RefusingModel",
                "  batch_size: 2",
                "  images_per_prompt: 1",
                "general:",
                "  num_gpu: 1",
                f"  output_dir: {root / 'out'}",
                f"  dataset_dir: {Path(DATASET_DIR).resolve()}",
                "evaluation:",
                f"  benchmark: {', '.join(benchmarks)}",
                f"  dataset_limit: {dataset_limit}",
                "  evaluator_config:",
                *evaluator_lines,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    run_cli(launch, {"PYTHONPATH": str(root), "REFUSE_DOC": refuse_doc}, timeout=3600)
    summaries = sorted((root / "out" / "runs" / "refusing" / "none").glob("*/eval*/summary.json"))
    return {path.parent.parent.name: json.loads(path.read_text(encoding="utf-8")) for path in summaries}


def _check(tmp_path: Path, benchmarks: list[str], evaluator_lines: list[str]) -> None:
    missing = _summaries(tmp_path / "missing", benchmarks, evaluator_lines, dataset_limit=3, refuse_doc="2")
    two_docs = _summaries(tmp_path / "two_docs", benchmarks, evaluator_lines, dataset_limit=2, refuse_doc="")
    assert sorted(missing) == sorted(two_docs) == sorted(benchmarks)
    counts = ("num_expected_samples", "num_missing_images", "coverage")
    for name in benchmarks:
        summary, reference = missing[name], two_docs[name]
        assert summary["num_missing_images"] >= 1 and reference["num_missing_images"] == 0, name
        assert (summary["num_expected_samples"], summary["num_evaluated"]) == (3, 2), name
        # The same documents are scored in both runs, out of three here and of two there.
        assert summary["coverage"] == pytest.approx(reference["coverage"] * 2 / 3), name
        scores = {key: value for key, value in summary.items() if key not in counts}
        assert scores == {key: value for key, value in reference.items() if key not in counts}, name


def test_reward_scores_leave_out_a_document_with_a_missing_image(tmp_path: Path) -> None:
    lines = ["    reward_model_config:", "      backend: dummy", "      config_path: reward.yaml"]
    _check(tmp_path, builtin_benchmarks(), lines)


def test_judge_scores_leave_out_a_document_with_a_missing_image(tmp_path: Path) -> None:
    judged = [name for name in builtin_benchmarks() if get_benchmark_spec(name).process_request is not None]
    with fake_judge_server() as judge:
        judge_config = judge.write_config(tmp_path / "judge_fake.yaml")
        _check(tmp_path, judged, ["    mllm_as_judge_config:", f"      config_path: {judge_config}"])
