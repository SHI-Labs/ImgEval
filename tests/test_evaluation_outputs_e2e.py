"""A run bundle's results are of images made with the generation settings of the images it holds, or it has none.

`summary.json`, `results.jsonl` and `run_manifest.json` (and `debug_failure.json`) are removed before they can become
untrue. When a run starts to generate, the results that were made from images of other generation settings go,
whichever evaluator gave them; those of the same settings stay, also when the images are drawn again, so a second
evaluator is added by running the launch file again with it. They go as well when the run replaces an image that
was made from other inputs (the benchmark's data changed), and stay when it only adds images. When an evaluation
starts, the previous results of its own directory go. So a run with other settings that dies while it generates,
and an evaluation that fails or is interrupted, leave no summary of an earlier run behind. The judge's reply log is
kept.

The runs go through the command line, with an adapter that draws grey images of a given shade (the dummy reward
model's score is their brightness, so a summary tells which images it scored) and can be made to crash.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from PIL import Image

from img_eval.benchmarks.base import GenerationPlan
from img_eval.cli_paths import generation_dir
from img_eval.config import RunConfig
from img_eval.inference.base import BaseImageModel, Instance
from img_eval.pipeline.generation import run_generation
from img_eval.pipeline.runtime import Factories
from img_eval.utils.distributed import DistributedContext
from img_eval.utils.run_manifest import generation_fingerprint
from tests.golden_support import GOLDEN_DIR, REPO_ROOT, ChatReply, ChatServer, chat_server, run_cli

_SHADE_MODEL = '''
import os

from PIL import Image

from img_eval.inference.base import BaseImageModel


class ShadeModel(BaseImageModel):
    """Grey images of `shade`. Crashes after CRASH_AFTER images: an environment variable, not a setting."""

    def __init__(self, model_name, model_path, shade=128):
        super().__init__(model_name, model_path)
        self.shade, self.count = int(shade), 0
        self.crash_after = int(os.environ.get("CRASH_AFTER", "-1"))

    def generate(self, requests):
        images = []
        for _ in requests:
            if 0 <= self.crash_after <= self.count:
                raise RuntimeError("simulated crash")
            self.count += 1
            images.append(Image.new("RGB", (16, 16), (self.shade,) * 3))
        return images
'''
_REWARD = {"reward_model_config": {"backend": "dummy", "config_path": "reward.yaml"}}
_RESULTS = ["results.jsonl", "run_manifest.json", "summary.json"]


def _judge(tmp_path: Path, server: ChatServer, model: str = "fake-judge") -> dict[str, Any]:
    config = tmp_path / f"judge_{model}.yaml"
    config.write_text(yaml.safe_dump({"backend": "remote", "api_pool": [server.api(model)]}), encoding="utf-8")
    return {"mllm_as_judge_config": {"config_path": str(config)}}


def _launch(
    tmp_path: Path,
    shade: int | str,
    evaluator: dict[str, Any],
    *,
    overwrite: bool = True,
    benchmark: str = "golden_t2i",
    images_per_prompt: int = 1,
    **evaluation: Any,
) -> Path:
    (tmp_path / "shade_model.py").write_text(_SHADE_MODEL, encoding="utf-8")
    content = {
        "generation": {
            "model_name": "shade",
            "model_path": "none",
            "adapter": "shade_model:ShadeModel",
            "shade": shade,
            "overwrite_existing": overwrite,
            "images_per_prompt": images_per_prompt,
        },
        "general": {"output_dir": str(tmp_path / "out"), "dataset_dir": str(tmp_path / "datasets")},
        "evaluation": {"benchmark": benchmark, "evaluator_config": evaluator, **evaluation},
    }
    launch = tmp_path / "launch.yaml"
    launch.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return launch


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    return {"PYTHONPATH": os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")])), **extra}


def _bundle(tmp_path: Path, benchmark: str = "golden_t2i") -> Path:
    return tmp_path / "out" / "runs" / "shade" / "none" / benchmark


def _evaluations(bundle: Path) -> dict[str, list[str]]:
    """The bundle's directories other than gen/ (its evaluation directories) and the files in each."""
    return {
        path.name: sorted(entry.name for entry in path.iterdir())
        for path in sorted(bundle.iterdir())
        if path.is_dir() and path.name != "gen"
    }


def _score(bundle: Path, evaluation: str) -> float:
    return json.loads((bundle / evaluation / "summary.json").read_text(encoding="utf-8"))["overall_score"]


def _shades(bundle: Path) -> set[int]:
    shades = set()
    for path in (bundle / "gen").glob("*.png"):
        with Image.open(path) as image:
            shades.add(image.getpixel((0, 0))[0])
    return shades


def test_a_run_with_other_settings_that_dies_while_generating_leaves_no_earlier_scores(tmp_path: Path) -> None:
    """Setting A completes; setting B replaces two of its four images and crashes. The results go when the first
    image is about to change, not earlier."""
    env = _env(tmp_path)
    bundle = _bundle(tmp_path)
    run_cli(_launch(tmp_path, 200, _REWARD), env)
    assert _evaluations(bundle) == {"eval_dummy": _RESULTS}
    assert _score(bundle, "eval_dummy") == pytest.approx(200 / 255, abs=1e-6)

    # A run that stops before it writes an image (its model cannot be built) changes nothing: setting A's results
    # still describe the images.
    summary = (bundle / "eval_dummy" / "summary.json").read_bytes()
    proc = run_cli(_launch(tmp_path, "dark", _REWARD), env, expect_success=False)
    assert proc.returncode == 1 and "invalid literal for int()" in proc.stderr
    assert _shades(bundle) == {200} and (bundle / "eval_dummy" / "summary.json").read_bytes() == summary

    proc = run_cli(_launch(tmp_path, 20, _REWARD), {**env, "CRASH_AFTER": "2"}, expect_success=False)
    assert proc.returncode == 1 and "simulated crash" in proc.stderr
    # gen/ now holds images of both settings, and no score of setting A's images is left to be read as the bundle's.
    assert _shades(bundle) == {20, 200}
    assert _evaluations(bundle) == {}
    assert (
        "[GENERATION] Removed the results of earlier evaluations (eval_dummy/): they scored images that were not "
        "made with this run's generation settings" in proc.stderr
    )


def test_a_failed_evaluation_leaves_no_summary(tmp_path: Path) -> None:
    """The images stay and their evaluation is run again: once with the judge out of order, once with a benchmark
    hook that raises. Each failure leaves no summary, and the evaluation that succeeds after them only its own files."""
    benchmark = tmp_path / "benchmarks" / "fragile_t2i"
    shutil.copytree(GOLDEN_DIR / "benchmarks" / "golden_t2i", benchmark)
    yaml_path = benchmark / "benchmark.yaml"
    yaml_path.write_text(yaml_path.read_text(encoding="utf-8").replace("golden_t2i", "fragile_t2i"), encoding="utf-8")
    utils = benchmark / "utils.py"
    utils.write_text(
        utils.read_text(encoding="utf-8").replace(
            "def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:\n",
            "def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:\n"
            '    if __import__("os").environ.get("BREAK_AGGREGATE"):\n'
            '        raise KeyError("broken hook")\n',
        ),
        encoding="utf-8",
    )
    assert "broken hook" in utils.read_text(encoding="utf-8")
    env = _env(tmp_path, IMG_EVAL_BENCHMARK_PATHS=str(benchmark.parent))
    bundle = _bundle(tmp_path, "fragile_t2i")

    def launch(judge: ChatServer, model: str = "fake-judge") -> Path:
        return _launch(tmp_path, 200, _judge(tmp_path, judge, model), overwrite=False, benchmark="fragile_t2i")

    with chat_server(lambda body: "4") as judge, chat_server(lambda body: ChatReply(status=500)) as down:
        run_cli(launch(judge), env)
        assert _evaluations(bundle) == {"eval": _RESULTS}

        proc = run_cli(launch(down, "judge-down"), env, expect_success=False)
        assert proc.returncode == 1 and "judge requests failed" in proc.stderr
        assert f"[EVALUATION] Removed the results of the previous evaluation in {bundle / 'eval'}" in proc.stderr
        assert _evaluations(bundle) == {}

        proc = run_cli(launch(judge), {**env, "BREAK_AGGREGATE": "1"}, expect_success=False)
        assert proc.returncode == 1 and "broken hook" in proc.stderr
        assert _evaluations(bundle) == {"eval": ["debug_failure.json"]}

        run_cli(launch(judge), env)
        assert _evaluations(bundle) == {"eval": _RESULTS}


def test_an_interrupted_evaluation_leaves_only_the_reply_log(tmp_path: Path) -> None:
    asked, release = threading.Event(), threading.Event()

    def stuck(body: dict[str, Any]) -> str:
        asked.set()
        release.wait(120)
        return "4"

    env = _env(tmp_path)
    bundle = _bundle(tmp_path)
    with chat_server(lambda body: "4") as judge:
        run_cli(_launch(tmp_path, 200, _judge(tmp_path, judge), log_judge_responses=True), env)
    replies = (bundle / "eval" / "judge_responses.jsonl").read_bytes()
    assert _evaluations(bundle) == {"eval": ["judge_responses.jsonl", *_RESULTS]}

    with chat_server(stuck) as judge:
        # Another judge model: the logged replies are not to its requests, so they are sent, and kept waiting.
        evaluation = {"log_judge_responses": True, "overwrite_responses": False}
        launch = _launch(tmp_path, 200, _judge(tmp_path, judge, "slow-judge"), overwrite=False, **evaluation)
        run_env = {**os.environ, "IMG_EVAL_BENCHMARK_PATHS": str(GOLDEN_DIR / "benchmarks"), "CUDA_VISIBLE_DEVICES": ""}
        run_env.update({"HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1", **env})
        proc = subprocess.Popen(
            [sys.executable, "-m", "img_eval.cli", str(launch)],
            cwd=REPO_ROOT, env=run_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            assert asked.wait(120), "the judge was never asked"
            proc.send_signal(signal.SIGINT)
            assert proc.wait(timeout=120) == 128 + signal.SIGINT
        finally:
            release.set()
            proc.kill()

    # No summary of the first evaluation is left; what the judge had answered is, for overwrite_responses: false.
    assert _evaluations(bundle) == {"eval": ["judge_responses.jsonl"]}
    assert (bundle / "eval" / "judge_responses.jsonl").read_bytes() == replies


def test_results_of_the_same_settings_stay_whichever_evaluator_gave_them(tmp_path: Path) -> None:
    """A second evaluator is added by running the launch file again with it. The first one's results stay whether
    the images are kept or drawn again, and go when a run draws images of other settings."""
    env = _env(tmp_path)
    bundle = _bundle(tmp_path)
    with chat_server(lambda body: "4") as judge:
        run_cli(_launch(tmp_path, 200, _REWARD), env)
        reward_summary = (bundle / "eval_dummy" / "summary.json").read_bytes()

        # The default, overwrite_existing: true: the images are drawn again, with the settings they had.
        proc = run_cli(_launch(tmp_path, 200, _judge(tmp_path, judge)), env)
        assert "[GENERATION] Plan ready: total_prompts=4 total_images=4 pending=4" in proc.stderr
        assert "Removed the results" not in proc.stderr
        assert _evaluations(bundle) == {"eval": _RESULTS, "eval_dummy": _RESULTS}
        assert (bundle / "eval_dummy" / "summary.json").read_bytes() == reward_summary
        judge_summary = (bundle / "eval" / "summary.json").read_bytes()

        # A run that draws the images again and dies part-way: gen/ holds images of these settings only.
        proc = run_cli(_launch(tmp_path, 200, _REWARD), {**env, "CRASH_AFTER": "2"}, expect_success=False)
        assert proc.returncode == 1 and "Removed the results" not in proc.stderr
        assert _evaluations(bundle) == {"eval": _RESULTS, "eval_dummy": _RESULTS}
        assert (bundle / "eval" / "summary.json").read_bytes() == judge_summary
        assert (bundle / "eval_dummy" / "summary.json").read_bytes() == reward_summary

        # Other settings: the images are replaced, and with them go the scores both evaluators gave the old ones.
        proc = run_cli(_launch(tmp_path, 20, _judge(tmp_path, judge), overwrite=False), env)
        assert "[GENERATION] Removed the results of earlier evaluations (eval/, eval_dummy/)" in proc.stderr
        assert _shades(bundle) == {20}
        assert _evaluations(bundle) == {"eval": _RESULTS}
        manifest = json.loads((bundle / "eval" / "run_manifest.json").read_text(encoding="utf-8"))
        assert manifest["model"]["adapter_kwargs"] == {"shade": 20}


def test_results_of_images_that_record_no_settings_go_when_a_run_generates(tmp_path: Path) -> None:
    """Images made elsewhere and put into gen/: nothing shows what they were made with, so nothing shows that a
    run which generates leaves them as they were scored. As long as no run generates, every evaluator scores them."""
    env = _env(tmp_path)
    bundle = _bundle(tmp_path)
    (bundle / "gen").mkdir(parents=True)
    for index in range(4):
        Image.new("RGB", (16, 16), (90, 90, 90)).save(bundle / "gen" / f"doc-{index:06d}-0.png")

    with chat_server(lambda body: "4") as judge:
        run_cli(_launch(tmp_path, 200, _REWARD, overwrite=False), env)
        proc = run_cli(_launch(tmp_path, 200, _judge(tmp_path, judge), overwrite=False), env)
        assert "Removed the results" not in proc.stderr
        assert _evaluations(bundle) == {"eval": _RESULTS, "eval_dummy": _RESULTS}
        assert _score(bundle, "eval_dummy") == pytest.approx(90 / 255, abs=1e-6)
        manifest = json.loads((bundle / "eval_dummy" / "run_manifest.json").read_text(encoding="utf-8"))
        assert manifest["generation"]["unrecorded_images"] == 4

        # The same launch file with overwrite_existing: true draws the images itself: the placed ones are replaced,
        # and the scores they got do not describe what is in gen/ now.
        proc = run_cli(_launch(tmp_path, 200, _judge(tmp_path, judge)), env)
        assert "[GENERATION] Removed the results of earlier evaluations (eval/, eval_dummy/)" in proc.stderr
        assert _shades(bundle) == {200}
        assert _evaluations(bundle) == {"eval": _RESULTS}


def test_results_go_when_a_run_replaces_images_made_from_other_inputs(tmp_path: Path) -> None:
    """A benchmark's data file changes between runs with the same generation settings. A run that only adds images,
    or generates none, leaves every image the earlier results scored in place: they stay. A run that replaces an
    image because its prompt is another now (an edited prompt, documents that moved) takes them all away."""
    benchmark = tmp_path / "benchmarks" / "edited_t2i"
    shutil.copytree(GOLDEN_DIR / "benchmarks" / "golden_t2i", benchmark)
    yaml_path = benchmark / "benchmark.yaml"
    yaml_path.write_text(yaml_path.read_text(encoding="utf-8").replace("golden_t2i", "edited_t2i"), encoding="utf-8")
    data = benchmark / "data.jsonl"
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]

    def write(documents: list[dict[str, Any]]) -> None:
        data.write_text("".join(json.dumps(document) + "\n" for document in documents), encoding="utf-8")

    env = _env(tmp_path, IMG_EVAL_BENCHMARK_PATHS=str(benchmark.parent))
    bundle = _bundle(tmp_path, "edited_t2i")
    removed = "Removed the results of earlier evaluations"
    with chat_server(lambda body: "4") as server:
        reward = {"evaluator": _REWARD, "benchmark": "edited_t2i"}
        judge = {"evaluator": _judge(tmp_path, server), "benchmark": "edited_t2i"}
        run_cli(_launch(tmp_path, 200, **reward), env)
        run_cli(_launch(tmp_path, 200, **judge, overwrite=False), env)
        judged = (bundle / "eval" / "summary.json").read_bytes()

        # A document more at the end: its image is added, none is replaced.
        write([*rows, {"prompt": "a green bicycle leaning on a wall", "category": "object"}])
        proc = run_cli(_launch(tmp_path, 200, **reward, overwrite=False), env)
        assert "[GENERATION] Plan ready: total_prompts=5 total_images=5 pending=1" in proc.stderr
        assert removed not in proc.stderr and (bundle / "eval" / "summary.json").read_bytes() == judged

        # Fewer documents than the judge's results cover, and a second image for each: three images are added.
        proc = run_cli(_launch(tmp_path, 200, **reward, overwrite=False, images_per_prompt=2, dataset_limit=3), env)
        assert "[GENERATION] Plan ready: total_prompts=3 total_images=6 pending=3" in proc.stderr
        assert removed not in proc.stderr and (bundle / "eval" / "summary.json").read_bytes() == judged

        # A prompt is edited, and the run draws every image again (overwrite_existing: true): one of them is of
        # another prompt than the image both evaluators scored.
        rows[1]["prompt"] = "three dogs running on a beach"
        write(rows)
        proc = run_cli(_launch(tmp_path, 200, **reward), env)
        assert (
            f"[GENERATION] {removed} (eval/, eval_dummy/): this run replaces 1 images that were made from other "
            "inputs than the benchmark gives now" in proc.stderr
        )
        assert _evaluations(bundle) == {"eval_dummy": _RESULTS}

        # The first document is removed, so the others move up: a resumed run replaces their images.
        write(rows[1:])
        proc = run_cli(_launch(tmp_path, 200, **judge, overwrite=False), env)
        assert "[GENERATION] 3 existing images" in proc.stderr and "were generated from other inputs" in proc.stderr
        assert f"[GENERATION] {removed} (eval_dummy/): this run replaces 3 images" in proc.stderr
        assert _evaluations(bundle) == {"eval": _RESULTS}


class _Plan:
    def __init__(self, prompts: list[str] | None = None) -> None:
        self.prompts = prompts or [f"prompt {i}" for i in range(4)]

    def ensure_dataset(self) -> None:
        return None

    def build_generation_plan(self) -> GenerationPlan:
        samples = [
            {"sample_id": f"sample-{i}", "prompt": prompt, "subset": "default"} for i, prompt in enumerate(self.prompts)
        ]
        return GenerationPlan(subset_to_samples={"default": samples})


class _White(BaseImageModel):
    def __init__(self) -> None:
        super().__init__(model_name="fake", model_path="org/model")

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        return [Image.new("RGB", (8, 8), "white") for _ in requests]


def test_with_several_ranks_the_results_of_other_settings_go_before_any_rank_writes(tmp_path: Path) -> None:
    """Multi-GPU generation: the main rank goes through the evaluators' results once, when the session begins. What
    a result was made from is what its run manifest recorded about the images (`generation`)."""
    cfg = RunConfig(
        model_name="fake", model_path="org/model", benchmark="outputs_check", output_dir=str(tmp_path / "out"),
        overwrite_existing=False,
    )
    bundle = generation_dir(cfg).parent
    these = {"fingerprint": generation_fingerprint(cfg), "seed": cfg.seed, "unrecorded_images": 0}
    recorded: dict[str, Any] = {
        "eval": these,  # made from images of this run's settings: stays
        "eval_other_settings": {**these, "fingerprint": "0" * 64},
        "eval_other_seed": {**these, "seed": 1},
        "eval_placed_images": {**these, "unrecorded_images": 2},
        "eval_no_generation_manifest": None,
    }
    for name, generation in recorded.items():
        (bundle / name).mkdir(parents=True)
        for output in ("results.jsonl", "summary.json", "debug_failure.json"):
            (bundle / name / output).write_text("{}", encoding="utf-8")
        (bundle / name / "run_manifest.json").write_text(json.dumps({"generation": generation}), encoding="utf-8")
    (bundle / "eval_no_run_manifest").mkdir()
    (bundle / "eval_no_run_manifest" / "summary.json").write_text("{}", encoding="utf-8")
    (bundle / "eval_other_seed" / "judge_responses.jsonl").write_text("{}\n", encoding="utf-8")
    # A directory of the user's own in the bundle is none of the run's business, whatever its files are called.
    (bundle / "notes").mkdir()
    (bundle / "notes" / "summary.json").write_text("{}", encoding="utf-8")
    ranks = 3
    barrier = threading.Barrier(ranks, timeout=120)
    state = SimpleNamespace(wait_for_everyone=barrier.wait)
    factories = Factories(benchmark=lambda _run: _Plan(), model=lambda _run: _White())

    def rank(index: int) -> None:
        context = DistributedContext(
            enabled=True, world_size=ranks, rank=index, local_rank=index, is_main_process=index == 0, _state=state
        )
        run_generation([cfg], distributed=context, factories=factories)

    with ThreadPoolExecutor(max_workers=ranks) as pool:
        list(pool.map(rank, range(ranks)))

    assert len(list(generation_dir(cfg).glob("*.png"))) == 4
    kept = {
        "eval": ["debug_failure.json", *_RESULTS],
        "eval_other_seed": ["judge_responses.jsonl"],
        "notes": ["summary.json"],
    }
    assert _evaluations(bundle) == kept

    # Nothing left to generate: no session begins, and no result is looked at.
    (bundle / "eval_other_seed" / "summary.json").write_text("{}", encoding="utf-8")
    barrier.reset()
    with ThreadPoolExecutor(max_workers=ranks) as pool:
        list(pool.map(rank, range(ranks)))
    assert _evaluations(bundle) == {**kept, "eval_other_seed": ["judge_responses.jsonl", "summary.json"]}


def test_with_several_ranks_the_results_go_when_an_image_of_other_inputs_is_replaced(tmp_path: Path) -> None:
    """Multi-GPU generation, the same settings throughout: what decides is whether the session replaces an image
    that was made from another prompt, whether it resumes or draws every image again."""
    cfg = RunConfig(
        model_name="fake", model_path="org/model", benchmark="inputs_check", output_dir=str(tmp_path / "out"),
        overwrite_existing=False,
    )
    bundle = generation_dir(cfg).parent
    ranks = 3

    def generate(cfg: RunConfig, prompts: list[str]) -> None:
        barrier = threading.Barrier(ranks, timeout=120)
        state = SimpleNamespace(wait_for_everyone=barrier.wait)
        factories = Factories(benchmark=lambda _run: _Plan(prompts), model=lambda _run: _White())

        def rank(index: int) -> None:
            context = DistributedContext(
                enabled=True, world_size=ranks, rank=index, local_rank=index, is_main_process=index == 0, _state=state
            )
            run_generation([cfg], distributed=context, factories=factories)

        with ThreadPoolExecutor(max_workers=ranks) as pool:
            list(pool.map(rank, range(ranks)))

    def score() -> None:
        """Results of two evaluators, made from images of these settings."""
        these = {"fingerprint": generation_fingerprint(cfg), "seed": cfg.seed, "unrecorded_images": 0}
        for name in ("eval", "eval_dummy"):
            (bundle / name).mkdir(exist_ok=True)
            (bundle / name / "summary.json").write_text("{}", encoding="utf-8")
            (bundle / name / "run_manifest.json").write_text(json.dumps({"generation": these}), encoding="utf-8")

    scored = {"eval": ["run_manifest.json", "summary.json"], "eval_dummy": ["run_manifest.json", "summary.json"]}
    prompts = [f"prompt {i}" for i in range(4)]
    again = cfg.model_copy(update={"overwrite_existing": True})
    generate(cfg, prompts)
    score()

    # The same requests drawn again, and a request more: every image the results scored is of the prompt it had.
    generate(again, prompts)
    generate(cfg, [*prompts, "prompt 4"])
    assert _evaluations(bundle) == scored

    # Another prompt for an image that exists, in a resumed run and in one that draws every image again.
    generate(cfg, ["another prompt", *prompts[1:], "prompt 4"])
    assert _evaluations(bundle) == {}
    score()
    generate(again, ["another prompt", "one more", *prompts[2:], "prompt 4"])
    assert _evaluations(bundle) == {}
