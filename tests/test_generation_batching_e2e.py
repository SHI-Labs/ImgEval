from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from img_eval.benchmarks.base import GenerationPlan
from img_eval.cli_paths import generation_dir
from img_eval.config import load_launch_config
from img_eval.inference.base import BaseImageModel, Instance
from img_eval.pipeline.generation import run_generation
from img_eval.pipeline.runtime import Factories
from img_eval.utils.distributed import DistributedContext
from img_eval.utils.images import generated_image_filename
from tests.golden_support import CONFIG_ROOT


class _FakeBenchmark:
    def ensure_dataset(self) -> None:
        return None

    def build_generation_plan(self) -> GenerationPlan:
        return GenerationPlan(
            subset_to_samples={
                "default": [
                    {"sample_id": "sample-a", "prompt": "a cat", "subset": "default"},
                    {"sample_id": "sample-b", "prompt": "a dog", "subset": "default"},
                ]
            }
        )


class _FakeModel(BaseImageModel):
    def __init__(self) -> None:
        super().__init__(model_name="fake", model_path="fake/path")
        self.batch_sizes: list[int] = []

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        self.batch_sizes.append(len(requests))
        return [Image.new("RGB", (8, 8), color="white") for _ in requests]


class _RecordingStageProgress:
    def __init__(self) -> None:
        self.updated = 0
        self.messages: list[str] = []

    def update(self, advance: int = 1, message: str | None = None) -> None:
        self.updated += int(advance)
        if message is not None:
            self.messages.append(str(message))

    def message(self, text: str) -> None:
        self.messages.append(str(text))


class _RecordingReporter:
    def __init__(self) -> None:
        self.stage_total: int | None = None
        self.stage_unit: str | None = None
        self.stage_progress = _RecordingStageProgress()

    @contextmanager
    def stage(self, stage: str, total: int | None = None, unit: str = "item"):
        assert stage == "generation"
        self.stage_total = total
        self.stage_unit = unit
        yield self.stage_progress


def test_generation_batch_size_and_samples_per_prompt_work_together(tmp_path: Path) -> None:
    launch_path = tmp_path / "launch.yaml"
    output_dir = tmp_path / "outputs"
    launch_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "  batch_size: 3",
                "  images_per_prompt: 2",
                "evaluation:",
                "  benchmark: wise",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                "      config_path: judge_shared.yaml",
                "general:",
                f"  output_dir: {output_dir}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = load_launch_config(launch_path, config_root=CONFIG_ROOT).runs[0]

    fake_model = _FakeModel()

    summary = run_generation(
        [cfg],
        factories=Factories(benchmark=lambda _run: _FakeBenchmark(), model=lambda _run: fake_model),
    )[cfg.benchmark]

    assert fake_model.batch_sizes == [3, 1]

    subset_summary = summary["subsets"]["default"]
    output_dir = Path(str(subset_summary["output_dir"]))
    assert subset_summary["num_prompts"] == 2
    assert subset_summary["num_images"] == 4
    assert len(list(output_dir.glob("*.png"))) == 4


def test_generation_overwrite_false_skips_existing_images(tmp_path: Path) -> None:
    launch_path = tmp_path / "launch.yaml"
    output_dir = tmp_path / "outputs"
    launch_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "  batch_size: 2",
                "  overwrite_existing: false",
                "  images_per_prompt: 2",
                "evaluation:",
                "  benchmark: wise",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                "      config_path: judge_shared.yaml",
                "general:",
                f"  output_dir: {output_dir}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = load_launch_config(launch_path, config_root=CONFIG_ROOT).runs[0]

    fake_model = _FakeModel()

    run_generation([cfg], factories=Factories(benchmark=lambda _run: _FakeBenchmark(), model=lambda _run: fake_model))
    assert fake_model.batch_sizes == [2, 2]

    run_generation([cfg], factories=Factories(benchmark=lambda _run: _FakeBenchmark(), model=lambda _run: fake_model))
    assert fake_model.batch_sizes == [2, 2]


def test_generation_progress_tracks_main_rank_local_shard(tmp_path: Path) -> None:
    launch_path = tmp_path / "launch.yaml"
    output_dir = tmp_path / "outputs"
    launch_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "  batch_size: 2",
                "  overwrite_existing: true",
                "  images_per_prompt: 1",
                "evaluation:",
                "  benchmark: wise",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                "      config_path: judge_shared.yaml",
                "general:",
                f"  output_dir: {output_dir}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = load_launch_config(launch_path, config_root=CONFIG_ROOT).runs[0]

    class _TenPromptBenchmark(_FakeBenchmark):
        def build_generation_plan(self) -> GenerationPlan:
            return GenerationPlan(
                subset_to_samples={
                    "default": [
                        {"sample_id": f"sample-{idx}", "prompt": f"prompt-{idx}", "subset": "default"}
                        for idx in range(10)
                    ]
                }
            )

    fake_model = _FakeModel()
    recording_reporter = _RecordingReporter()

    distributed = DistributedContext(
        enabled=True,
        world_size=2,
        rank=0,
        local_rank=0,
        is_main_process=True,
        _state=None,
    )

    run_generation(
        [cfg],
        distributed=distributed,
        factories=Factories(
            benchmark=lambda _run: _TenPromptBenchmark(),
            model=lambda _run: fake_model,
            reporter=lambda *_args: recording_reporter,
        ),
    )

    assert recording_reporter.stage_total == 5
    assert recording_reporter.stage_unit == "image"
    assert recording_reporter.stage_progress.updated == 5


def test_generation_distributed_overwrite_false_balances_pending_images(tmp_path: Path) -> None:

    launch_path = tmp_path / "launch.yaml"
    output_dir = tmp_path / "outputs"
    launch_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "  batch_size: 4",
                "  overwrite_existing: false",
                "  images_per_prompt: 2",
                "evaluation:",
                "  benchmark: wise",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                "      config_path: judge_shared.yaml",
                "general:",
                f"  output_dir: {output_dir}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = load_launch_config(launch_path, config_root=CONFIG_ROOT).runs[0]

    class _EightPromptBenchmark(_FakeBenchmark):
        def build_generation_plan(self) -> GenerationPlan:
            return GenerationPlan(
                subset_to_samples={
                    "default": [
                        {"sample_id": f"sample-{idx}", "prompt": f"prompt-{idx}", "subset": "default"}
                        for idx in range(8)
                    ]
                }
            )

    fake_model = _FakeModel()

    generation_root = generation_dir(cfg)
    generation_root.mkdir(parents=True, exist_ok=True)
    for prompt_idx in range(8):
        if prompt_idx in {1, 5}:
            continue
        prompt_id = f"sample-{prompt_idx}"
        for sample_index in range(2):
            image_path = generation_root / generated_image_filename(
                prompt_id=prompt_id,
                sample_index=sample_index,
                output_format="png",
            )
            Image.new("RGB", (8, 8), color="black").save(image_path)

    distributed = DistributedContext(
        enabled=True,
        world_size=4,
        rank=0,
        local_rank=0,
        is_main_process=True,
        _state=None,
    )

    run_generation(
        [cfg],
        distributed=distributed,
        factories=Factories(benchmark=lambda _run: _EightPromptBenchmark(), model=lambda _run: fake_model),
    )

    assert sum(fake_model.batch_sizes) == 1
    generated_path = generation_root / generated_image_filename(
        prompt_id="sample-1",
        sample_index=0,
        output_format="png",
    )
    assert generated_path.exists()
