"""Benchmark dataset loading: local data files in `dataset.path`, rows read only as far as `dataset_limit` needs
them, dataset images that are decoded where they are used instead of while reading rows or for the whole run, and a
pinned revision that no other cached revision stands in for."""

from __future__ import annotations

import importlib.util
import io
import json
import logging
import os
import shutil
from pathlib import Path

import pytest
from datasets import Dataset, Features, Sequence, Value
from datasets import Image as HFImage
from PIL import Image, ImageFile, PngImagePlugin

from img_eval.benchmarks.dataset_io import HuggingFaceDatasetSource, HuggingFaceDatasetSpec, load_dataset
from img_eval.benchmarks.functional import FunctionalBenchmarkPipeline
from img_eval.benchmarks.manager import BenchmarkTaskSpec, HFDatasetConfig
from img_eval.runtime_types import DatasetImageRef
from tests.golden_support import GOLDEN_DIR, fake_judge_server, run_cli, write_hub_cache_entry, write_launch

PROMPTS = ["a red cube", "a green sphere", "a blue cone"]
UTILS = '''
def doc_to_generation_plan(doc):
    return [{"prompt": doc["prompt"], "images": []}]
'''


def _write_benchmark(root: Path, name: str, dataset_path: str) -> Path:
    bench_dir = root / name
    bench_dir.mkdir(parents=True)
    (bench_dir / "benchmark.yaml").write_text(
        f"benchmark: {name}\ndataset:\n  path: {dataset_path}\n"
        "doc_to_generation_plan: !function utils.doc_to_generation_plan\n",
        encoding="utf-8",
    )
    (bench_dir / "utils.py").write_text(UTILS, encoding="utf-8")
    return bench_dir


def test_local_dataset_files_and_directories(tmp_path: Path) -> None:
    rows = [{"prompt": prompt} for prompt in PROMPTS]
    root = tmp_path / "benchmarks"

    jsonl = _write_benchmark(root, "local_jsonl", "prompts.jsonl")
    (jsonl / "prompts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    csv = _write_benchmark(root, "local_csv", "./data/prompts.csv")
    (csv / "data").mkdir()
    (csv / "data" / "prompts.csv").write_text("prompt\n" + "".join(f"{p}\n" for p in PROMPTS), encoding="utf-8")
    parquet = _write_benchmark(root, "local_parquet", "prompts.parquet")
    Dataset.from_list(rows).to_parquet(str(parquet / "prompts.parquet"))
    saved = _write_benchmark(root, "local_saved", "saved")
    Dataset.from_list(rows).save_to_disk(str(saved / "saved"))
    folder = _write_benchmark(root, "local_folder", "folder")
    (folder / "folder").mkdir()
    (folder / "folder" / "part-0.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    names = ["local_jsonl", "local_csv", "local_parquet", "local_saved", "local_folder"]
    launch = write_launch(
        tmp_path,
        ["    reward_model_config:", "      backend: dummy", "      config_path: reward.yaml"],
        benchmarks=", ".join(names),
        images_per_prompt=1,
    )
    run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(root)})

    for name in names:
        bundle = tmp_path / "out" / "runs" / "dummy" / "none" / name
        assert sorted(path.name for path in (bundle / "gen").glob("*.png")) == [
            f"doc-{index:06d}-0.png" for index in range(len(PROMPTS))
        ], name
        summary = json.loads((bundle / "eval_dummy" / "summary.json").read_text(encoding="utf-8"))
        assert summary["num_evaluated"] == len(PROMPTS), name


def test_missing_local_dataset_path_is_reported(tmp_path: Path) -> None:
    root = tmp_path / "benchmarks"
    _write_benchmark(root, "local_missing", "./prompts.jsonl")
    launch = write_launch(tmp_path, [], benchmarks="local_missing")  # generation only
    proc = run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(root)}, expect_success=False)
    assert proc.returncode != 0
    assert "looks like a local file or directory" in proc.stderr
    assert str(root / "local_missing" / "prompts.jsonl") in proc.stderr


def test_dataset_limit_reads_only_the_rows_it_keeps_and_decodes_no_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan reads rows only up to the last doc it keeps and defers image decoding until the images are used."""
    images = [Image.new("RGB", (4, 4), (index, 0, 0)) for index in range(40)]
    dataset = Dataset.from_dict(
        {"prompt": [f"edit {index}" for index in range(40)], "image": images},
        features=Features({"prompt": Value("string"), "image": HFImage()}),
    )
    dataset.save_to_disk(str(tmp_path / "rows"))

    decoded: list[int] = []
    original_decode = HFImage.decode_example

    def _counting_decode(self, value, token_per_repo_id=None):
        image = original_decode(self, value, token_per_repo_id=token_per_repo_id)
        decoded.append(image.getpixel((0, 0))[0])
        return image

    monkeypatch.setattr(HFImage, "decode_example", _counting_decode)

    visited: list[int] = []

    def _even_docs_only(doc: dict) -> list[dict]:
        index = int(doc["prompt"].split()[1])
        visited.append(index)
        return [{"prompt": doc["prompt"], "images": [doc["image"]]}] if index % 2 == 0 else []

    spec = BenchmarkTaskSpec(
        name="lazy_rows",
        yaml_path=tmp_path / "benchmark.yaml",
        dataset=HFDatasetConfig(
            path=str(tmp_path / "rows"),
            split="train",
            kwargs={"load_from_disk": True},
            preserve_media_columns=("image",),
        ),
        benchmark_args={},
        doc_to_generation_plan=_even_docs_only,
    )
    pipeline = FunctionalBenchmarkPipeline(
        dataset_dir=str(tmp_path / "cache"),
        spec=spec,
        benchmark_args={},
        model_name="dummy",
        dataset_limit=3,
        images_per_prompt=1,
        preferred_output_format="png",
    )
    pipeline.ensure_dataset()
    assert decoded == [], "preparing the dataset must not decode rows"

    samples = pipeline.load_dataset().samples
    assert [sample["sample_id"] for sample in samples] == ["doc-000000", "doc-000002", "doc-000004"]
    assert visited == [0, 1, 2, 3, 4], "only rows up to the last kept doc may be read"
    assert decoded == [], "building the plan must not decode images"
    refs = [sample["conditioning_images"][0].image for sample in samples]
    assert [ref.load().getpixel((0, 0))[0] for ref in refs] == [0, 2, 4]
    assert decoded == [0, 2, 4], "a ref decodes its image where it is used"


def _stored(image: Image.Image, image_format: str, **options: object) -> dict:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format, **options)
    return {"bytes": buffer.getvalue(), "path": None}


def test_rows_open_images_undecoded_only_where_datasets_would_not_change_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stored image is opened without decoding unless `datasets` changes it while decoding: an EXIF orientation
    (a JPEG's header, a PNG's eXIf or XMP chunk, which Pillow finds only by decoding) or the column's mode. Those are
    decoded by `datasets`; every row equals `datasets`' own rows."""
    rotated = Image.Exif()
    rotated[0x0112] = 6
    xmp = PngImagePlugin.PngInfo()
    xmp.add_itxt("XML:com.adobe.xmp", '<x:xmpmeta><rdf:Description tiff:Orientation="6"/></x:xmpmeta>')
    picture = Image.linear_gradient("L").resize((12, 8)).convert("RGB")
    picture.putpixel((0, 0), (255, 0, 0))
    columns = {
        "image": [
            _stored(picture, "PNG"),  # opened undecoded
            _stored(picture, "JPEG", exif=rotated.tobytes()),
            _stored(picture, "PNG", exif=rotated.tobytes()),
            _stored(picture, "PNG", pnginfo=xmp),
        ],
        "gray": [_stored(picture, "PNG")] * 4,  # the column's mode is L
        "pair": [[_stored(picture, "PNG"), _stored(picture.rotate(90, expand=True), "WEBP")]] * 4,
    }
    features = Features({"image": HFImage(), "gray": HFImage(mode="L"), "pair": Sequence(HFImage())})
    Dataset.from_dict(columns, features=features).save_to_disk(str(tmp_path / "rows"))
    rows = load_dataset(
        HuggingFaceDatasetSpec(
            name="stored",
            source=HuggingFaceDatasetSource(str(tmp_path / "rows"), "train", kwargs={"load_from_disk": True}),
            preserve_media_columns=("image", "gray", "pair"),
        ),
        dataset_dir=str(tmp_path / "cache"),
        logger=logging.getLogger(__name__),
    )

    decoded: list[str] = []
    original_decode = HFImage.decode_example

    def _counting_decode(self, value, token_per_repo_id=None):
        decoded.append(self.mode or "-")
        return original_decode(self, value, token_per_repo_id=token_per_repo_id)

    monkeypatch.setattr(HFImage, "decode_example", _counting_decode)
    read = list(rows)
    assert sorted(decoded) == ["-", "-", "-", "L", "L", "L", "L"], "only the rotated images and the L column decode"
    assert isinstance(read[0]["image"], ImageFile.ImageFile) and all(
        isinstance(image, ImageFile.ImageFile) for row in read for image in row["pair"]
    )

    def _pixels(image: Image.Image) -> tuple:
        return image.size, image.mode, image.tobytes()

    for index, row in enumerate(read):
        expected = rows._split[index]
        assert _pixels(row["image"]) == _pixels(expected["image"]), index
        assert _pixels(row["gray"]) == _pixels(expected["gray"]), index
        assert [_pixels(image) for image in row["pair"]] == [_pixels(image) for image in expected["pair"]], index
    assert [row["image"].size for row in read] == [(12, 8), (8, 12), (8, 12), (8, 12)]


def test_golden_fixtures_use_local_dataset_paths() -> None:
    # The golden runs cover both spellings of local data; keep them in place so those tests exercise them.
    assert "path: data.jsonl" in (GOLDEN_DIR / "benchmarks" / "golden_edit" / "benchmark.yaml").read_text()
    assert "path: ./data.jsonl" in (GOLDEN_DIR / "benchmarks" / "golden_multiturn" / "benchmark.yaml").read_text()
    assert os.path.exists(GOLDEN_DIR / "benchmarks" / "golden_edit" / "images" / "red_square.png")


IMAGE_HOOKS = """
def _color(doc):
    return list(doc["image"].getpixel((0, 0)))


def doc_to_generation_plan(doc):
    return [{"prompt": doc["prompt"], "images": [doc["image"]]}]


def process_request(doc, image_paths):
    text = f"rate {doc['prompt']} source={_color(doc)} size={list(doc['image'].size)}"
    content = [{"type": "image", "image": doc["image"]}, {"type": "image_path", "image_path": image_paths[0]}]
    return [
        {"messages": [{"role": "user", "content": [*content, {"type": "text", "text": f"{text} q{index}"}]}]}
        for index in range(2)
    ]


def process_results(doc, results=None):
    assert _color(doc) == [doc["index"] * 40, 0, 0], (doc["prompt"], _color(doc))
    return {"overall_score": float(len(results or [])), "color": _color(doc)}


def aggregate_results(results):
    return {"overall_score": sum(r["overall_score"] for r in results) / len(results), "num_evaluated": len(results)}
"""


def test_dataset_images_are_decoded_where_used(tmp_path: Path) -> None:
    sizes = [(6, 4), (5, 7), (8, 8)]
    images = [Image.new("RGB", size, (index * 40, 0, 0)) for index, size in enumerate(sizes)]
    Dataset.from_dict(
        {"prompt": [f"edit {index}" for index in range(3)], "index": [0, 1, 2], "image": images},
        features=Features({"prompt": Value("string"), "index": Value("int32"), "image": HFImage()}),
    ).save_to_disk(str(tmp_path / "rows"))
    bench_dir = tmp_path / "benchmarks" / "hf_images"
    bench_dir.mkdir(parents=True)
    (bench_dir / "benchmark.yaml").write_text(
        "benchmark: hf_images\ndataset:\n  path: ../../rows\n  preserve_media_columns: [image]\n"
        + "".join(f"{hook}: !function utils.{hook}\n" for hook in (
            "doc_to_generation_plan", "process_request", "process_results", "aggregate_results"
        )),
        encoding="utf-8",
    )
    (bench_dir / "utils.py").write_text(IMAGE_HOOKS, encoding="utf-8")

    # In process: plans and kept docs hold refs, not decoded images; refs decode to the original pixels.
    module_spec = importlib.util.spec_from_file_location("hf_images_utils", bench_dir / "utils.py")
    hooks = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(hooks)
    spec = BenchmarkTaskSpec(
        name="hf_images",
        yaml_path=bench_dir / "benchmark.yaml",
        dataset=HFDatasetConfig(
            path=str(tmp_path / "rows"),
            split="train",
            kwargs={"load_from_disk": True},
            preserve_media_columns=("image",),
        ),
        benchmark_args={},
        doc_to_generation_plan=hooks.doc_to_generation_plan,
        process_request=hooks.process_request,
        process_results=hooks.process_results,
        aggregate_results=hooks.aggregate_results,
    )
    pipeline = FunctionalBenchmarkPipeline(
        dataset_dir=str(tmp_path / "cache"),
        spec=spec,
        benchmark_args={},
        model_name="dummy",
        dataset_limit=-1,
        images_per_prompt=1,
        preferred_output_format="png",
    )
    plan = pipeline.build_generation_plan()
    refs = [item["conditioning_images"][0].image for item in plan.subset_to_samples["default"]]
    assert all(isinstance(ref, DatasetImageRef) for ref in refs)
    assert [ref.load().tobytes() for ref in refs] == [image.tobytes() for image in images]
    kept_docs = [entry.doc for entry in pipeline.load_dataset().metadata["doc_entries"]]
    assert not any(isinstance(value, Image.Image) for doc in kept_docs for value in doc.values())

    # Through the CLI: the dummy model edits the source images, hooks see the right pixels, the judge gets both images.
    with fake_judge_server() as judge:
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge.write_config(tmp_path / 'judge.yaml')}"],
            "hf_images",
            images_per_prompt=1,
        )
        run_cli(launch, extra_env={"IMG_EVAL_BENCHMARK_PATHS": str(tmp_path / "benchmarks")})
        requests = judge.request_snapshot()
    outputs = sorted((tmp_path / "out" / "runs").rglob("doc-*.png"))
    assert [Image.open(path).size for path in outputs] == sizes
    assert len(requests) == 6 and all(request["images"] == 2 for request in requests)
    previews = " ".join(request["text_head"] for request in requests)
    for index, size in enumerate(sizes):
        assert f"edit {index} source=[{index * 40}, 0, 0] size={list(size)}" in previews
    summary = json.loads(next((tmp_path / "out" / "runs").rglob("summary.json")).read_text(encoding="utf-8"))
    assert summary["num_evaluated"] == 3


def test_hook_changes_to_dataset_images_are_kept(tmp_path: Path) -> None:
    """Images a hook replaces or fills in stay as the hook left them; only untouched dataset images become refs."""
    sources = [Image.new("RGB", (8, 6), (index * 50, 10, 10)) for index in range(2)]
    references = [None, Image.new("RGB", (5, 5), (0, 99, 0))]
    Dataset.from_dict(
        {"prompt": ["a", "b"], "source": sources, "reference": references},
        features=Features({"prompt": Value("string"), "source": HFImage(), "reference": HFImage()}),
    ).save_to_disk(str(tmp_path / "rows"))

    def plan(doc: dict) -> list[dict]:
        doc["source"] = doc["source"].resize((2, 2))  # replaced by the hook
        if doc["reference"] is None:
            doc["reference"] = doc["source"]  # null column filled by the hook
        return [{"prompt": doc["prompt"], "images": [doc["source"], doc["reference"]]}]

    spec = BenchmarkTaskSpec(
        name="hook_changes",
        yaml_path=tmp_path / "benchmark.yaml",
        dataset=HFDatasetConfig(
            path=str(tmp_path / "rows"),
            split="train",
            kwargs={"load_from_disk": True},
            preserve_media_columns=("source", "reference"),
        ),
        benchmark_args={},
        doc_to_generation_plan=plan,
    )
    pipeline = FunctionalBenchmarkPipeline(
        dataset_dir=str(tmp_path / "cache"),
        spec=spec,
        benchmark_args={},
        model_name="dummy",
        dataset_limit=-1,
        images_per_prompt=1,
        preferred_output_format="png",
    )
    first, second = (
        [conditioning.image for conditioning in item["conditioning_images"]]
        for item in pipeline.build_generation_plan().subset_to_samples["default"]
    )
    assert [image.size for image in first] == [(2, 2), (2, 2)]
    assert isinstance(second[0], Image.Image) and second[0].size == (2, 2)
    assert isinstance(second[1], DatasetImageRef) and second[1].load().tobytes() == references[1].tobytes()

    first_doc, second_doc = (entry.doc for entry in pipeline.load_dataset().metadata["doc_entries"])
    assert first_doc["source"].size == (2, 2) and first_doc["reference"] is first_doc["source"]
    assert second_doc["source"].size == (2, 2) and not isinstance(second_doc["reference"], Image.Image)
    with pipeline._dataset_images_attached(second_doc) as attached:
        assert attached["reference"].tobytes() == references[1].tobytes()
    assert not isinstance(second_doc["reference"], Image.Image)


def test_hook_replacing_one_image_of_a_list_column_is_kept(tmp_path: Path) -> None:
    """A hook (process_request) that swaps one image of a list column, e.g. for a resized copy, keeps it for the next
    hook (process_results); the list's other images go back to refs."""
    gallery = [Image.new("RGB", (8, 6), (50, 10, 10)), Image.new("RGB", (4, 4), (0, 0, 9))]
    Dataset.from_dict(
        {"prompt": ["a"], "gallery": [gallery]},
        features=Features({"prompt": Value("string"), "gallery": Sequence(HFImage())}),
    ).save_to_disk(str(tmp_path / "rows"))
    spec = BenchmarkTaskSpec(
        name="list_changes",
        yaml_path=tmp_path / "benchmark.yaml",
        dataset=HFDatasetConfig(
            path=str(tmp_path / "rows"),
            split="train",
            kwargs={"load_from_disk": True},
            preserve_media_columns=("gallery",),
        ),
        benchmark_args={},
        doc_to_generation_plan=lambda doc: [{"prompt": doc["prompt"]}],
    )
    pipeline = FunctionalBenchmarkPipeline(
        dataset_dir=str(tmp_path / "cache"),
        spec=spec,
        benchmark_args={},
        model_name="dummy",
        dataset_limit=-1,
        images_per_prompt=1,
        preferred_output_format="png",
    )
    doc = pipeline.load_dataset().metadata["doc_entries"][0].doc
    with pipeline._dataset_images_attached(doc) as attached:  # process_request
        attached["gallery"][0] = attached["gallery"][0].resize((2, 2))
    assert not isinstance(doc["gallery"][1], Image.Image)
    with pipeline._dataset_images_attached(doc) as attached:  # process_results
        assert [image.size for image in attached["gallery"]] == [(2, 2), (4, 4)]
        assert attached["gallery"][1].tobytes() == gallery[1].tobytes()


_OLD, _NEW = "a" * 40, "b" * 40  # two commits of the Hub dataset org/bench


def _cache_entry(cache: Path, commit: str, prompts: list[str], modified: int = 0) -> Path:
    return write_hub_cache_entry(cache, "org/bench", commit, prompts, modified=modified)


def _run_hub_benchmarks(
    tmp_path: Path, cache: Path, revisions: dict[str, str | None], expect_success: bool = True, **env: str
):
    """Generate for benchmarks on org/bench, one per name with its ``revision`` line (None: no revision), with the
    Hub offline as in every test run: the library can only take what the cache holds."""
    work = tmp_path / f"run{len(list(tmp_path.glob('run*')))}"
    for name, revision in revisions.items():
        bench = _write_benchmark(work / "benchmarks", name, "org/bench\n  split: test")
        if revision is not None:
            yaml_path = bench / "benchmark.yaml"
            yaml_text = yaml_path.read_text(encoding="utf-8")
            yaml_path.write_text(
                yaml_text.replace("  split: test\n", f"  split: test\n  kwargs:\n    revision: {revision}\n"),
                encoding="utf-8",
            )
    launch = write_launch(work, [], benchmarks=", ".join(revisions), images_per_prompt=1, dataset_dir=cache)
    environment = {"IMG_EVAL_BENCHMARK_PATHS": str(work / "benchmarks"), **env}
    proc = run_cli(launch, environment, expect_success=expect_success)
    images = {
        name: len(list((work / "out" / "runs" / "dummy" / "none" / name / "gen").glob("*.png"))) for name in revisions
    }
    return proc, " ".join(proc.stderr.split()), images


def test_a_pinned_dataset_loads_offline_from_the_cache_entry_of_its_revision(tmp_path: Path) -> None:
    """The legitimate offline run: the pinned revision was downloaded once, and it is what the cache gives."""
    cache = tmp_path / "cache"
    _cache_entry(cache, _OLD, ["an old cat"])
    _cache_entry(cache, _NEW, ["a new cat", "a new dog"], modified=60)  # the one the library falls back to

    # Also with small datasets set to load into memory: a pinned one is read from its cache files all the same.
    for env in ({}, {"HF_DATASETS_IN_MEMORY_MAX_SIZE": "1000000000"}):
        _, log, images = _run_hub_benchmarks(tmp_path, cache, {"pinned": _NEW}, **env)
        assert images == {"pinned": 2}
        assert f"Loaded pinned dataset=org/bench revision={_NEW}" in log


def test_a_stale_cache_entry_does_not_stand_in_for_the_pinned_revision(tmp_path: Path) -> None:
    """Offline, or when the Hub fails, `datasets` loads the most recently modified cache entry whatever revision was
    asked for, and warns. A pinned benchmark fails instead of scoring another revision's documents."""
    cache = tmp_path / "cache"
    stale = _cache_entry(cache, _OLD, ["an old cat"], modified=60)

    proc, log, images = _run_hub_benchmarks(tmp_path, cache, {"pinned": _NEW}, expect_success=False)
    assert proc.returncode == 1 and images == {"pinned": 0}
    assert (f"RuntimeError: Dataset org/bench is pinned to revision {_NEW}, but revision {_OLD} was loaded from the "
            "dataset cache.") in log
    assert "The pinned revision is not in the cache: run with a connection to the Hub, which downloads it" in log
    assert f"(the stale entry {stale} can be removed)" in log

    # The pinned revision is cached as well, but the other entry is the more recent one: the library still takes it.
    pinned = _cache_entry(cache, _NEW, ["a new cat", "a new dog"])
    proc, log, images = _run_hub_benchmarks(tmp_path, cache, {"pinned": _NEW}, expect_success=False)
    assert proc.returncode == 1 and images == {"pinned": 0}
    assert f"but revision {_OLD} was loaded from the dataset cache." in log
    assert f"The pinned revision is in the cache too ({pinned}): run with a connection to the Hub, or remove" in log
    assert f"or remove the entry {stale}." in log

    shutil.rmtree(stale)  # what the message says to do
    _, _, images = _run_hub_benchmarks(tmp_path, cache, {"pinned": _NEW})
    assert images == {"pinned": 2}


def test_a_dataset_that_is_not_pinned_to_a_commit_is_not_checked(tmp_path: Path) -> None:
    """A branch or tag names no single commit, and no revision asks for none: what the cache holds is loaded."""
    cache = tmp_path / "cache"
    _cache_entry(cache, _OLD, ["an old cat"])

    _, log, images = _run_hub_benchmarks(tmp_path, cache, {"on_branch": "main", "on_tag": "v1.0", "unpinned": None})
    assert images == {"on_branch": 1, "on_tag": 1, "unpinned": 1}
    assert f"Loaded unpinned dataset=org/bench revision={_OLD}" in log  # the log still says which revision it was


def test_a_revision_that_yaml_reads_as_a_number_is_rejected(tmp_path: Path) -> None:
    """Unquoted, a revision of digits only is a number: 40 zeros are the integer 0, which pins nothing and used to
    let the cached revision through. In quotes it is a revision, and it is checked."""
    cache = tmp_path / "cache"
    _cache_entry(cache, _OLD, ["an old cat"])
    zeros = "0" * 40

    proc, log, images = _run_hub_benchmarks(tmp_path, cache, {"pinned": zeros}, expect_success=False)
    assert proc.returncode == 2 and images == {"pinned": 0}
    assert "Invalid dataset.kwargs.revision in" in log
    assert "YAML reads the value as the int 0, not as text. Write the revision in quotes." in log

    proc, log, images = _run_hub_benchmarks(tmp_path, cache, {"pinned": f'"{zeros}"'}, expect_success=False)
    assert proc.returncode == 1 and images == {"pinned": 0}
    assert f"Dataset org/bench is pinned to revision {zeros}, but revision {_OLD} was loaded" in log


def test_a_pin_that_cannot_be_verified_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The revision that was loaded is read from the cache directory of the split's files. Where there is none to
    read, a pinned dataset fails: the pin would not be enforced."""
    import datasets

    loaded: list[Dataset] = []
    calls: list[dict] = []

    def fake_load_dataset(**kwargs: object) -> Dataset:
        calls.append(kwargs)
        return loaded[-1]

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)

    def load(**kwargs: object) -> int:
        source = HuggingFaceDatasetSource(dataset_id="org/bench", split="test", kwargs=kwargs)
        spec = HuggingFaceDatasetSpec(name="bench", source=source)
        return len(load_dataset(spec, dataset_dir=str(tmp_path / "cache"), logger=logging.getLogger("test")))

    loaded.append(Dataset.from_list([{"prompt": "a cat"}]))  # in memory: no cache files
    with pytest.raises(RuntimeError, match="cannot tell which revision was loaded.*it was loaded into memory"):
        load(revision=_NEW, keep_in_memory=True)
    assert load() == load(revision="main") == 1  # not pinned to a commit: not checked

    local = tmp_path / "cache" / "json" / "default-0123456789abcdef" / "0.0.0" / "0123456789abcdef"
    Dataset.from_list([{"prompt": "a cat"}]).save_to_disk(local)
    loaded.append(Dataset.from_file(str(next(local.glob("*.arrow")))))
    with pytest.raises(RuntimeError, match="are not in a directory named after a commit.*remove the revision"):
        load(revision=_NEW)  # a full commit hash on a dataset that takes none
    assert load() == 1  # as every local dataset is: without a revision, and not checked

    commit_dir = _cache_entry(tmp_path / "cache", _NEW, ["a cat", "a dog"])
    loaded.append(Dataset.from_file(str(commit_dir / "bench-test.arrow")))
    assert load(revision=_NEW) == load(revision=_NEW.upper()) == 2
    # A pinned dataset is asked for from its cache files; the library's default is left alone otherwise.
    assert [call.get("keep_in_memory") for call in calls] == [True, None, None, False, None, False, False]
