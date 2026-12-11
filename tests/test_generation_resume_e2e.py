"""A resumed run (overwrite_existing: false) regenerates images whose inputs have changed since generation.

Each generated image records a digest of what it was generated from (prompt, request type, input images) in its EXIF;
a resumed run keeps an existing image only if the benchmark inputs match the recorded digest. An image that records
nothing (another tool's) is kept: overwrite_existing: false does not replace files it cannot identify. One that
records its inputs but no settings is checked like the others, by its inputs.
The settings side of the record is covered in test_generation_fingerprint_e2e.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import datasets
from PIL import Image

from img_eval.utils.images import GenerationRecord, recorded_generation, save_image_atomically
from tests.golden_support import run_cli, write_launch

_NAME = "resume_check"
_UTILS = '''
from img_eval.runtime_types import PreviousTurnOutput


def doc_to_generation_plan(doc):
    if doc["source_image"] is None:
        return [{"prompt": doc["prompt"]}]
    plan = [{"prompt": doc["prompt"], "images": [doc["source_image"]]}]
    if doc["sample_id"].startswith("turns"):
        plan.append({"prompt": "then make it brighter", "images": [PreviousTurnOutput()]})
    return plan
'''
_FEATURES = datasets.Features(
    {"sample_id": datasets.Value("string"), "prompt": datasets.Value("string"), "source_image": datasets.Image()}
)


def _source(color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", (32, 24), color)


def _write_benchmark(root: Path, data_file: str, docs: list[dict[str, Any]]) -> None:
    bench = root / _NAME
    bench.mkdir(parents=True, exist_ok=True)
    (bench / "utils.py").write_text(_UTILS, encoding="utf-8")
    (bench / "benchmark.yaml").write_text(
        "\n".join(
            [
                f"benchmark: {_NAME}",
                "dataset:",
                "  path: parquet",
                "  split: train",
                "  kwargs:",
                f"    data_files: {data_file}",
                "  preserve_media_columns:",
                "    - source_image",
                "doc_to_generation_plan: !function utils.doc_to_generation_plan",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    columns = {key: [doc[key] for doc in docs] for key in ("sample_id", "prompt", "source_image")}
    datasets.Dataset.from_dict(columns, features=_FEATURES).to_parquet(str(bench / data_file))


def _state(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_ino, stat.st_mtime_ns


def _inputs(path: Path) -> str | None:
    record = recorded_generation(path)
    return None if record is None else record.inputs


def _rewrite(path: Path, record: GenerationRecord | None) -> None:
    """The same pixels with another record (None: none at all, like an image saved by another tool)."""
    with Image.open(path) as image:
        pixels = image.convert("RGB")
    copy = Image.new("RGB", pixels.size)
    copy.paste(pixels)
    save_image_atomically(copy, path, record)


def test_resumed_run_generates_again_the_images_whose_inputs_changed(tmp_path: Path) -> None:
    docs = [
        {"sample_id": "t2i-changed", "prompt": "a red apple", "source_image": None},
        {"sample_id": "t2i-same", "prompt": "a blue car", "source_image": None},
        {"sample_id": "edit-same", "prompt": "make the sky purple", "source_image": _source((200, 30, 30))},
        {"sample_id": "edit-changed", "prompt": "add a hat", "source_image": _source((30, 200, 30))},
        {"sample_id": "turns-changed", "prompt": "add a moon", "source_image": _source((30, 30, 200))},
        {"sample_id": "turns-same", "prompt": "add a sun", "source_image": _source((90, 90, 90))},
        {"sample_id": "t2i-unrecorded", "prompt": "a yellow kite", "source_image": None},
        {"sample_id": "t2i-inputs-only-same", "prompt": "a brown dog", "source_image": None},
        {"sample_id": "t2i-inputs-only-changed", "prompt": "a grey cat", "source_image": None},
    ]
    benchmarks = tmp_path / "benchmarks"
    _write_benchmark(benchmarks, "data.parquet", docs)
    launch = write_launch(tmp_path, [], benchmarks=_NAME, images_per_prompt=1)
    env = {"IMG_EVAL_BENCHMARK_PATHS": str(benchmarks)}
    run_cli(launch, env)

    gen = tmp_path / "out" / "runs" / "dummy" / "none" / _NAME / "gen"
    names = sorted(path.name for path in gen.glob("*.png"))
    assert len(names) == 11  # 7 one-turn docs, 2 two-turn docs
    assert all(_inputs(gen / name) for name in names)
    # An image of another tool records nothing; one of an img_eval that did not record settings yet, its inputs only.
    _rewrite(gen / "t2i-unrecorded-0.png", None)
    assert recorded_generation(gen / "t2i-unrecorded-0.png") is None
    for name in ("t2i-inputs-only-same-0.png", "t2i-inputs-only-changed-0.png"):
        _rewrite(gen / name, GenerationRecord(inputs=_inputs(gen / name)))
        assert recorded_generation(gen / name).settings is None
    before = {name: (_state(gen / name), _inputs(gen / name)) for name in names}

    # The dataset is updated: prompts, and the source images of an edit and of the first turn of a two-turn edit.
    docs[0]["prompt"] = "a green apple"
    docs[3]["source_image"] = _source((30, 210, 30))
    docs[4]["source_image"] = _source((30, 30, 210))
    docs[6]["prompt"] = "a white kite"  # of the image that records nothing: the change cannot be seen
    docs[8]["prompt"] = "a black cat"
    _write_benchmark(benchmarks, "data_v2.parquet", docs)
    proc = run_cli(launch, env)

    changed = {name for name in names if _state(gen / name) != before[name][0]}
    assert changed == {
        "t2i-changed-0.png",
        "edit-changed-0.png",
        "turns-changed__turn01-0.png",
        "turns-changed__turn02-0.png",  # it reads the first turn's image
        "t2i-inputs-only-changed-0.png",  # no settings recorded, but its inputs are
    }
    for name in changed:
        record = recorded_generation(gen / name)
        assert record.inputs not in (None, before[name][1]) and record.settings
    assert f"5 existing images in {gen} were generated from other inputs" in proc.stderr
    # The two images without settings whose inputs did not change, as far as they record them, stay as they are.
    assert f"2 existing images in {gen} are kept, but they do not record the settings" in proc.stderr
    assert recorded_generation(gen / "t2i-unrecorded-0.png") is None
    assert recorded_generation(gen / "t2i-inputs-only-same-0.png").settings is None

    # Nothing changed since: everything is kept.
    after = {name: _state(gen / name) for name in names}
    proc = run_cli(launch, env)
    assert {name: _state(gen / name) for name in names} == after
    assert "generating them again" not in proc.stderr
    assert f"2 existing images in {gen} are kept, but they do not record the settings" in proc.stderr
