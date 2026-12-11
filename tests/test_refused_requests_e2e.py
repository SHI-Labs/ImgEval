"""A request the model's provider refuses yields no image and the run goes on.

An adapter returns `Refusal(reason)` in place of the image. The run writes no file for it (and no placeholder),
lists it in `gen/refusals.jsonl`, counts it in the generation manifest and warns; evaluation finds the image missing
and leaves its document out; a resumed run asks again, unless `keep_refusals: true` takes the recorded refusals as
final. A request that fails still stops the run.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from img_eval.benchmarks.base import GenerationPlan
from img_eval.cli_paths import generation_dir
from img_eval.config import RunConfig
from img_eval.inference.base import BaseImageModel, Instance, Refusal
from img_eval.pipeline.generation import run_generation
from img_eval.pipeline.runtime import Factories
from img_eval.utils.distributed import DistributedContext
from img_eval.utils.images import recorded_generation
from img_eval.utils.run_manifest import load_generation_manifest, load_refusals
from tests.golden_support import GOLDEN_DIR, run_cli

# A dummy model whose "provider" refuses the documents named in REFUSE_DOCS (first image of each document) and fails
# those named in FAIL_DOCS. It logs every request it receives to ASKED_LOG.
_REFUSING_MODEL = '''
import os

from img_eval.inference.base import Refusal
from img_eval.models.dummy import DummyModel


def _docs(name):
    return {int(token) for token in os.environ.get(name, "").split(",") if token}


class RefusingModel(DummyModel):
    def generate(self, requests):
        outputs = super().generate(requests)
        for position, request in enumerate(requests):
            doc = request.metadata["doc_index"]
            with open(os.environ["ASKED_LOG"], "a", encoding="utf-8") as log:
                log.write(f"{request.prompt_id}-{request.sample_index}\\n")
            if doc in _docs("FAIL_DOCS"):
                raise RuntimeError("503 the service is unavailable")
            first_of_doc = "_p" not in request.prompt_id or request.prompt_id.endswith("_p00")
            if doc in _docs("REFUSE_DOCS") and first_of_doc:
                outputs[position] = Refusal("content_policy_violation: the prompt was blocked")
        return outputs
'''


def _launch(
    tmp_path: Path, benchmark: str, *, overwrite: bool = False, images_per_prompt: int = 1, **generation: object
) -> Path:
    (tmp_path / "refusing_model.py").write_text(_REFUSING_MODEL, encoding="utf-8")
    launch = tmp_path / "launch.yaml"
    launch.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: refusing",
                "  model_path: none",
                "  adapter: refusing_model:RefusingModel",
                "  batch_size: 2",
                f"  images_per_prompt: {images_per_prompt}",
                f"  overwrite_existing: {str(overwrite).lower()}",
                *(f"  {key}: {json.dumps(value)}" for key, value in generation.items()),
                "general:",
                "  num_gpu: 1",
                f"  output_dir: {tmp_path / 'out'}",
                f"  dataset_dir: {tmp_path / 'datasets'}",
                "evaluation:",
                f"  benchmark: {benchmark}",
                "  dataset_limit: -1",
                "  evaluator_config:",
                "    reward_model_config:",
                "      backend: dummy",
                "      config_path: reward.yaml",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return launch


def _run(
    tmp_path: Path, launch: Path, *, refuse: str = "", fail: str = "", expect_success: bool = True, **extra_env: str
):
    asked = tmp_path / "asked.log"
    asked.unlink(missing_ok=True)
    env = {
        "PYTHONPATH": os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")])),
        "REFUSE_DOCS": refuse,
        "FAIL_DOCS": fail,
        "ASKED_LOG": str(asked),
        **extra_env,
    }
    proc = run_cli(launch, env, expect_success=expect_success)
    return proc, (asked.read_text(encoding="utf-8").split() if asked.exists() else [])


def _bundle(tmp_path: Path, benchmark: str) -> Path:
    return tmp_path / "out" / "runs" / "refusing" / "none" / benchmark


def _journal(bundle: Path) -> list[dict]:
    """The lines of gen/refusals.jsonl as they are."""
    path = bundle / "gen" / "refusals.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _refusals(bundle: Path) -> list[dict[str, str]]:
    """Which images were refused and why."""
    return [{"image": line["image"], "reason": line["reason"]} for line in _journal(bundle)]


def _manifest(bundle: Path) -> dict:
    return json.loads((bundle / "gen" / "generation_manifest.json").read_text(encoding="utf-8"))


def _images(bundle: Path) -> list[str]:
    return sorted(path.name for path in (bundle / "gen").glob("*.png"))


def test_a_refused_request_leaves_no_image_and_the_run_goes_on(tmp_path: Path) -> None:
    launch = _launch(tmp_path, "golden_t2i")
    proc, asked = _run(tmp_path, launch, refuse="1,3")
    bundle = _bundle(tmp_path, "golden_t2i")

    # No file for a refused request, and no placeholder; the others are written.
    assert sorted(asked) == [f"doc-00000{doc}-0" for doc in range(4)]
    assert _images(bundle) == ["doc-000000-0.png", "doc-000002-0.png"]
    # The record: which images, and the provider's reason.
    reason = "content_policy_violation: the prompt was blocked"
    assert _refusals(bundle) == [
        {"image": "doc-000001-0", "reason": reason},
        {"image": "doc-000003-0", "reason": reason},
    ]
    manifest = _manifest(bundle)
    assert manifest["complete"] is True and manifest["refused_images"] == 2
    # Each line also records what the image would have recorded: its request's inputs, the settings, the seed.
    for line, image in zip(_journal(bundle), ("doc-000000-0.png", "doc-000002-0.png")):
        written = recorded_generation(bundle / "gen" / image)
        assert (line["settings"], line["seed"]) == (manifest["fingerprint"], 0) == (written.settings, written.seed)
        assert len(line["inputs"]) == 64 and line["inputs"] != written.inputs
        assert sorted(line) == ["image", "inputs", "reason", "seed", "settings"]
    assert (
        "[GENERATION] 2 of 4 images were refused by the model's provider and do not exist "
        "(doc-000001-0, doc-000003-0)" in proc.stderr
    )
    assert "asks for them again, unless keep_refusals: true takes these refusals as final" in proc.stderr
    assert "[GENERATION] DONE images=2" in proc.stderr

    # Evaluation finds the images missing: their documents are left out and the summary counts them.
    summary = json.loads((bundle / "eval_dummy" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["num_missing_images"], summary["num_evaluated"]) == (2, 2)
    results = (bundle / "eval_dummy" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert sorted(json.loads(line)["doc_id"] for line in results) == [0, 2]
    assert "[EVALUATION] golden_t2i: 2 images are missing; the model's provider refused 2" in proc.stderr
    run_manifest = json.loads((bundle / "eval_dummy" / "run_manifest.json").read_text(encoding="utf-8"))
    assert run_manifest["generation"]["refused_images"] == 2


def test_a_resumed_run_asks_again_for_the_refused_images_only(tmp_path: Path) -> None:
    launch = _launch(tmp_path, "golden_t2i")
    _run(tmp_path, launch, refuse="1,3")
    bundle = _bundle(tmp_path, "golden_t2i")

    # Still refused: asked again, recorded again (not twice).
    _, asked = _run(tmp_path, launch, refuse="3")
    assert sorted(asked) == ["doc-000001-0", "doc-000003-0"]
    assert [refusal["image"] for refusal in _refusals(bundle)] == ["doc-000003-0"]
    assert len(_images(bundle)) == 3

    # No longer refused: the image is written and the record is gone.
    proc, asked = _run(tmp_path, launch)
    assert asked == ["doc-000003-0"]
    assert len(_images(bundle)) == 4 and not (bundle / "gen" / "refusals.jsonl").exists()
    manifest = json.loads((bundle / "gen" / "generation_manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] is True and manifest["refused_images"] == 0
    assert "were refused" not in proc.stderr and "images are missing" not in proc.stderr
    summary = json.loads((bundle / "eval_dummy" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["num_missing_images"], summary["num_evaluated"]) == (0, 4)


def test_keep_refusals_takes_the_recorded_refusals_as_final(tmp_path: Path) -> None:
    """A bundle with refused images is scored again without a request to the provider."""
    _run(tmp_path, _launch(tmp_path, "golden_t2i"), refuse="1,3")
    bundle = _bundle(tmp_path, "golden_t2i")
    journal, manifest = (bundle / "gen" / "refusals.jsonl").read_bytes(), _manifest(bundle)

    # The provider would draw both by now; it is not asked, and the model is not even built.
    proc, asked = _run(tmp_path, _launch(tmp_path, "golden_t2i", keep_refusals=True))
    assert asked == []
    assert "[GENERATION] Plan ready: total_prompts=4 total_images=4 pending=0" in proc.stderr
    assert (
        "[GENERATION] 2 images that the model's provider refused in an earlier run are not requested again "
        "(keep_refusals: true)" in proc.stderr
    )
    assert "[GENERATION] No image is left to request; skipping model startup" in proc.stderr
    # The record stands as it was, and the run reports the missing images like the run that met the refusals.
    assert (bundle / "gen" / "refusals.jsonl").read_bytes() == journal and _manifest(bundle) == manifest
    assert manifest["refused_images"] == 2 and manifest["complete"] is True
    assert "[GENERATION] 2 of 4 images were refused by the model's provider and do not exist" in proc.stderr
    assert "does not ask for them again (keep_refusals: true)" in proc.stderr
    assert "[GENERATION] DONE images=2" in proc.stderr
    assert "[EVALUATION] golden_t2i: 2 images are missing; the model's provider refused 2" in proc.stderr
    summary = json.loads((bundle / "eval_dummy" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["num_missing_images"], summary["num_evaluated"]) == (2, 2)
    run_manifest = json.loads((bundle / "eval_dummy" / "run_manifest.json").read_text(encoding="utf-8"))
    assert run_manifest["generation"]["refused_images"] == 2

    # Without the option the run asks again.
    _, asked = _run(tmp_path, _launch(tmp_path, "golden_t2i"))
    assert sorted(asked) == ["doc-000001-0", "doc-000003-0"] and len(_images(bundle)) == 4


def test_kept_refusals_stand_beside_the_images_still_to_generate(tmp_path: Path) -> None:
    """A resumed run with missing images asks for those, not for the refused ones, and lists both kinds after."""
    _run(tmp_path, _launch(tmp_path, "golden_t2i"), refuse="1")
    bundle = _bundle(tmp_path, "golden_t2i")
    (kept,) = _journal(bundle)
    (bundle / "gen" / "doc-000002-0.png").unlink()
    (bundle / "gen" / "doc-000003-0.png").unlink()

    proc, asked = _run(tmp_path, _launch(tmp_path, "golden_t2i", keep_refusals=True), refuse="3")
    assert sorted(asked) == ["doc-000002-0", "doc-000003-0"]
    assert "[GENERATION] Plan ready: total_prompts=4 total_images=4 pending=2" in proc.stderr
    assert _images(bundle) == ["doc-000000-0.png", "doc-000002-0.png"]
    assert _journal(bundle)[0] == kept
    assert [refusal["image"] for refusal in _refusals(bundle)] == ["doc-000001-0", "doc-000003-0"]
    manifest = _manifest(bundle)
    assert manifest["refused_images"] == 2 and manifest["complete"] is True
    assert [session["pending_images"] for session in manifest["sessions"]] == [4, 2]
    assert "[GENERATION] 2 of 4 images were refused by the model's provider and do not exist" in proc.stderr


def test_a_refusal_is_kept_only_for_the_request_and_settings_it_was_recorded_for(tmp_path: Path) -> None:
    """Like an image: other settings, or another prompt for the document, make it another request."""
    source = GOLDEN_DIR / "benchmarks" / "golden_t2i"
    benchmark = tmp_path / "benchmarks" / "edited_t2i"
    shutil.copytree(source, benchmark)
    yaml_path = benchmark / "benchmark.yaml"
    yaml_path.write_text(yaml_path.read_text(encoding="utf-8").replace("golden_t2i", "edited_t2i"), encoding="utf-8")
    paths = {"IMG_EVAL_BENCHMARK_PATHS": str(benchmark.parent)}
    _run(tmp_path, _launch(tmp_path, "edited_t2i"), refuse="1,3", **paths)
    bundle = _bundle(tmp_path, "edited_t2i")

    # The benchmark now gives document 1 another prompt: that is a request the provider has not refused.
    rows = (benchmark / "data.jsonl").read_text(encoding="utf-8").splitlines()
    rows[1] = json.dumps({**json.loads(rows[1]), "prompt": "three dogs running on a beach"})
    (benchmark / "data.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    proc, asked = _run(tmp_path, _launch(tmp_path, "edited_t2i", keep_refusals=True), refuse="1,3", **paths)
    assert asked == ["doc-000001-0"]
    requested_again = "images that the model's provider refused in an earlier run are requested again"
    assert f"[GENERATION] 1 {requested_again}" in proc.stderr
    assert [refusal["image"] for refusal in _refusals(bundle)] == ["doc-000003-0", "doc-000001-0"]

    # Other settings (another seed): every image is another request, the refused ones included.
    proc, asked = _run(tmp_path, _launch(tmp_path, "edited_t2i", keep_refusals=True, seed=5), refuse="3", **paths)
    assert sorted(asked) == [f"doc-00000{doc}-0" for doc in range(4)]
    assert f"[GENERATION] 2 {requested_again}" in proc.stderr
    assert [(line["image"], line["seed"]) for line in _journal(bundle)] == [("doc-000003-0", 5)]
    assert _manifest(bundle)["refused_images"] == 1

    # A line that does not record what was refused (as an earlier img_eval wrote it) is not kept either.
    journal = bundle / "gen" / "refusals.jsonl"
    journal.write_text('{"image": "doc-000003-0", "reason": "blocked"}\n', encoding="utf-8")
    _, asked = _run(tmp_path, _launch(tmp_path, "edited_t2i", keep_refusals=True, seed=5), refuse="3", **paths)
    assert asked == ["doc-000003-0"]
    assert sorted(_journal(bundle)[0]) == ["image", "inputs", "reason", "seed", "settings"]


def test_kept_refusals_of_a_multi_turn_document_keep_its_later_turns_unrequested(tmp_path: Path) -> None:
    _run(tmp_path, _launch(tmp_path, "golden_multiturn"), refuse="1")
    bundle = _bundle(tmp_path, "golden_multiturn")
    journal = _journal(bundle)
    assert [line["image"] for line in journal] == ["doc-000001_p00-0", "doc-000001_p01-0", "doc-000001_p02-0"]

    proc, asked = _run(tmp_path, _launch(tmp_path, "golden_multiturn", keep_refusals=True))
    assert asked == [] and _journal(bundle) == journal
    assert "[GENERATION] No image is left to request; skipping model startup" in proc.stderr

    # A turn of the other document is missing: it is generated, and the refused document stays as recorded.
    (bundle / "gen" / "doc-000000_p01-0.png").unlink()
    _, asked = _run(tmp_path, _launch(tmp_path, "golden_multiturn", keep_refusals=True))
    assert asked == ["doc-000000_p01-0"] and _journal(bundle) == journal
    assert _manifest(bundle)["refused_images"] == 3 and len(_images(bundle)) == 2


def test_keep_refusals_needs_a_resumed_run(tmp_path: Path) -> None:
    """overwrite_existing: true asks for every image again, so there is nothing to keep: the launch file is wrong."""
    launch = _launch(tmp_path, "golden_t2i", overwrite=True, keep_refusals=True)
    proc, asked = _run(tmp_path, launch, expect_success=False)
    assert proc.returncode != 0 and asked == []
    assert "generation.keep_refusals: true keeps the refusals of a run that is resumed" in proc.stderr
    assert not (tmp_path / "out").exists()


def test_an_image_of_an_earlier_run_does_not_stand_in_for_a_refused_one(tmp_path: Path) -> None:
    _run(tmp_path, _launch(tmp_path, "golden_t2i"))
    bundle = _bundle(tmp_path, "golden_t2i")
    assert len(_images(bundle)) == 4

    # Generating everything again: the provider now refuses document 2, whose old image must not be scored.
    _run(tmp_path, _launch(tmp_path, "golden_t2i", overwrite=True), refuse="2")
    assert _images(bundle) == ["doc-000000-0.png", "doc-000001-0.png", "doc-000003-0.png"]
    summary = json.loads((bundle / "eval_dummy" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["num_missing_images"], summary["num_evaluated"]) == (1, 3)


def test_one_refused_image_of_several_per_prompt_leaves_the_document_out(tmp_path: Path) -> None:
    """With images_per_prompt > 1 the model refuses per image; a document is scored only with all its images."""
    launch = _launch(tmp_path, "golden_t2i", images_per_prompt=2)
    (tmp_path / "refusing_model.py").write_text(
        _REFUSING_MODEL.replace("and first_of_doc:", "and request.sample_index == 1:"), encoding="utf-8"
    )
    _run(tmp_path, launch, refuse="0")
    bundle = _bundle(tmp_path, "golden_t2i")
    assert [refusal["image"] for refusal in _refusals(bundle)] == ["doc-000000-1"]
    assert len(_images(bundle)) == 7
    summary = json.loads((bundle / "eval_dummy" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["num_missing_images"], summary["num_evaluated"]) == (1, 3)


def test_turns_that_read_a_refused_turn_are_not_requested(tmp_path: Path) -> None:
    """Multi-turn editing: without the first turn's image the later turns of that document cannot be made."""
    launch = _launch(tmp_path, "golden_multiturn")
    proc, asked = _run(tmp_path, launch, refuse="1")
    bundle = _bundle(tmp_path, "golden_multiturn")

    assert sorted(asked) == ["doc-000000_p00-0", "doc-000000_p01-0", "doc-000001_p00-0"]
    assert _images(bundle) == ["doc-000000_p00-0.png", "doc-000000_p01-0.png"]
    assert _refusals(bundle) == [
        {"image": "doc-000001_p00-0", "reason": "content_policy_violation: the prompt was blocked"},
        {"image": "doc-000001_p01-0", "reason": "not requested: its input image doc-000001_p00 was refused"},
        {"image": "doc-000001_p02-0", "reason": "not requested: its input image doc-000001_p01 was refused"},
    ]
    assert "[GENERATION] 3 of 5 images were refused by the model's provider and do not exist" in proc.stderr
    summary = json.loads((bundle / "eval_dummy" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["num_missing_images"], summary["num_evaluated"]) == (3, 1)

    # Resumed without the refusal: the whole chain of the document is generated.
    _, asked = _run(tmp_path, launch)
    assert sorted(asked) == ["doc-000001_p00-0", "doc-000001_p01-0", "doc-000001_p02-0"]
    assert len(_images(bundle)) == 5 and _refusals(bundle) == []


def test_a_request_that_fails_still_stops_the_run(tmp_path: Path) -> None:
    """Failures are not refusals: nothing is recorded as refused, and the run reports the failure."""
    launch = _launch(tmp_path, "golden_t2i")
    proc, _ = _run(tmp_path, launch, refuse="1", fail="2", expect_success=False)
    bundle = _bundle(tmp_path, "golden_t2i")

    assert proc.returncode != 0 and "503 the service is unavailable" in proc.stderr
    manifest = json.loads((bundle / "gen" / "generation_manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] is False
    assert not (bundle / "eval_dummy").exists()


class _Plan:
    """Six one-image documents, dealt to the ranks in turn."""

    def ensure_dataset(self) -> None:
        return None

    def build_generation_plan(self) -> GenerationPlan:
        samples = [{"sample_id": f"sample-{i}", "prompt": f"prompt {i}", "subset": "default"} for i in range(6)]
        return GenerationPlan(subset_to_samples={"default": samples})


class _RefusesOddSamples(BaseImageModel):
    def __init__(self) -> None:
        super().__init__(model_name="fake", model_path="org/model")

    def generate(self, requests: list[Instance]) -> list[Image.Image | Refusal]:
        refused = Refusal("blocked")
        return [refused if int(r.prompt_id[-1]) % 2 else Image.new("RGB", (8, 8), "white") for r in requests]


def test_the_refusals_of_every_rank_are_recorded_and_counted(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Multi-GPU generation: each rank appends its refusals; the main rank counts them all once every rank is done."""
    cfg = RunConfig(
        model_name="fake", model_path="org/model", benchmark="refusals_check", batch_size=2, overwrite_existing=True,
        output_dir=str(tmp_path / "out"),
    )
    ranks = 3
    asked: list[str] = []

    class _Recording(_RefusesOddSamples):
        def generate(self, requests: list[Instance]) -> list[Image.Image | Refusal]:
            asked.extend(request.prompt_id for request in requests)
            return super().generate(requests)

    def generate_on_every_rank(cfg: RunConfig) -> None:
        barrier = threading.Barrier(ranks, timeout=120)  # a rank that fails must not leave the others waiting
        state = SimpleNamespace(wait_for_everyone=barrier.wait)  # what Accelerate's state gives the real ranks
        factories = Factories(benchmark=lambda _run: _Plan(), model=lambda _run: _Recording())

        def rank(index: int) -> None:
            context = DistributedContext(
                enabled=True, world_size=ranks, rank=index, local_rank=index, is_main_process=index == 0, _state=state
            )
            run_generation([cfg], distributed=context, factories=factories)

        with ThreadPoolExecutor(max_workers=ranks) as pool:
            list(pool.map(rank, range(ranks)))

    with caplog.at_level(logging.WARNING):
        generate_on_every_rank(cfg)

    assert sorted(path.name for path in generation_dir(cfg).glob("*.png")) == [
        "sample-0-0.png", "sample-2-0.png", "sample-4-0.png",
    ]
    refusals = load_refusals(cfg)
    assert sorted(refusal["image"] for refusal in refusals) == ["sample-1-0", "sample-3-0", "sample-5-0"]
    manifest = load_generation_manifest(cfg)
    assert manifest["complete"] is True and manifest["refused_images"] == 3
    warnings = [record.getMessage() for record in caplog.records if "were refused" in record.getMessage()]
    assert len(warnings) == 1 and warnings[0].startswith("[GENERATION] 3 of 6 images were refused")

    # Resumed with keep_refusals after an image went missing: the main rank starts the journal with the kept lines
    # while the others read it, and no rank asks for a refused image again.
    (generation_dir(cfg) / "sample-2-0.png").unlink()
    asked.clear()
    resumed = cfg.model_copy(update={"overwrite_existing": False, "keep_refusals": True})
    generate_on_every_rank(resumed)

    assert asked == ["sample-2"]
    assert sorted(load_refusals(resumed), key=lambda refusal: refusal["image"]) == sorted(
        refusals, key=lambda refusal: refusal["image"]
    )
    manifest = load_generation_manifest(resumed)
    assert manifest["complete"] is True and manifest["refused_images"] == 3
    assert [session["pending_images"] for session in manifest["sessions"]] == [6, 1]
