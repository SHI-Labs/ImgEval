from __future__ import annotations

import re

from img_eval.benchmarks.manager import get_benchmark_spec, list_benchmarks
from tests.golden_support import REPO_ROOT


def test_benchmark_specs_load_successfully() -> None:
    """Verify every registered benchmark YAML loads without errors."""
    for benchmark_name in list_benchmarks():
        spec = get_benchmark_spec(benchmark_name)
        assert spec.name == benchmark_name
        assert spec.yaml_path.exists()
        assert callable(spec.doc_to_generation_plan)
        assert spec.process_request is None or callable(spec.process_request)
        assert spec.process_results is None or callable(spec.process_results)
        assert spec.aggregate_results is None or callable(spec.aggregate_results)
        assert isinstance(spec.benchmark_args, dict)
        assert spec.task_type in ("t2i", "image_edit")


def test_task_type_matches_the_task_column_of_the_docs() -> None:
    """``task_type`` is descriptive (no code reads it): it must at least agree with what the docs say the benchmark
    tests, and with whether its hooks plan edits (the three editing benchmarks keep the source image)."""
    docs = (REPO_ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    section = docs[docs.index("## Built-in benchmarks") :]
    task_column = dict(re.findall(r"^\| `([a-z0-9_]+)` \| (T2I|Edit) \|", section, flags=re.M))
    builtin = [name for name in list_benchmarks() if not name.startswith("golden_")]
    assert sorted(task_column) == sorted(builtin)
    for name in builtin:
        spec = get_benchmark_spec(name)
        assert spec.task_type == {"T2I": "t2i", "Edit": "image_edit"}[task_column[name]], name
        assert (spec.task_type == "image_edit") == ("source_image" in spec.dataset.preserve_media_columns), name


def test_every_builtin_benchmark_pins_its_dataset_to_a_commit() -> None:
    """A Hub dataset that is not pinned changes under a released version: every built-in benchmark names the full
    commit hash of the revision it loads."""
    builtin = [name for name in list_benchmarks() if not name.startswith("golden_")]
    assert len(builtin) >= 15
    unpinned = {
        name: get_benchmark_spec(name).dataset.kwargs.get("revision")
        for name in builtin
        if not re.fullmatch(r"[0-9a-f]{40}", str(get_benchmark_spec(name).dataset.kwargs.get("revision")))
    }
    assert not unpinned, f"dataset.kwargs.revision must be a 40-character commit hash: {unpinned}"


def test_the_geneval_detector_reads_the_rubrics_of_the_revision_geneval_pins() -> None:
    """The geneval_detector backend loads GenEval's metadata itself: it must be the dataset and revision whose
    prompts the benchmark generates from."""
    source = (REPO_ROOT / "src" / "img_eval" / "evaluators" / "rewards" / "geneval_detector.py").read_text("utf-8")
    dataset = get_benchmark_spec("geneval").dataset
    assert f'_METADATA_DATASET = "{dataset.path}"' in source
    assert f'_METADATA_REVISION = "{dataset.kwargs["revision"]}"' in source
