from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import pytest
from datasets import Dataset, DatasetDict, Features, Value
from datasets import Image as HFImage
from PIL import Image

from img_eval.benchmarks.base import GenerationPlan
from img_eval.benchmarks.dataset_io import HuggingFaceDatasetSource, HuggingFaceDatasetSpec
from img_eval.benchmarks.dataset_io import load_dataset as load_benchmark_dataset
from img_eval.benchmarks.functional import FunctionalBenchmarkPipeline
from img_eval.benchmarks.manager import BenchmarkTaskSpec, HFDatasetConfig, get_benchmark_spec, list_benchmarks
from img_eval.config import PipelineRunFileConfig, load_launch_config
from img_eval.inference.base import BaseImageModel, Instance
from img_eval.pipeline.generation import run_generation
from img_eval.pipeline.runtime import Factories
from img_eval.runtime_types import ConditioningImage, GeneratedImageRef
from img_eval.utils.io import load_yaml
from tests.golden_support import CONFIG_ROOT


class _StaticBenchmark:
    def __init__(self, samples: list[dict[str, object]]) -> None:
        self._samples = samples

    def ensure_dataset(self) -> None:
        return None

    def build_generation_plan(self) -> GenerationPlan:
        subset_to_samples: dict[str, list[dict[str, object]]] = {}
        for sample in self._samples:
            subset_to_samples.setdefault(str(sample["subset"]), []).append(sample)
        return GenerationPlan(subset_to_samples=subset_to_samples)


class _RecordingModel(BaseImageModel):
    def __init__(self) -> None:
        super().__init__(model_name="fake", model_path="fake/path")
        self.generate_batches: list[list[Instance]] = []
        self.edit_batches: list[list[Instance]] = []

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if any(r.conditioning_images for r in requests):
            self.edit_batches.append(list(requests))
            return [Image.new("RGB", (8, 8), color="black") for _ in requests]
        self.generate_batches.append(list(requests))
        return [Image.new("RGB", (8, 8), color="white") for _ in requests]


class _GenerateOnlyModel(BaseImageModel):
    def __init__(self) -> None:
        super().__init__(model_name="fake", model_path="fake/path")

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if any(r.conditioning_images for r in requests):
            raise NotImplementedError("Model adapter 'fake' does not support image-edit requests")
        return [Image.new("RGB", (8, 8), color="white") for _ in requests]


def _write_launch_config(tmp_path: Path) -> Path:
    launch_path = tmp_path / "launch.yaml"
    output_dir = tmp_path / "outputs"
    launch_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "  batch_size: 2",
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
    return launch_path


def test_dataset_loader_preserves_requested_media_columns(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "hf_dataset"
    source_image = Image.new("RGB", (8, 8), color="red")
    dataset = Dataset.from_list(
        [{"prompt": "edit the image", "source_image": source_image}],
        features=Features({"prompt": Value("string"), "source_image": HFImage()}),
    )
    DatasetDict({"test": dataset}).save_to_disk(str(dataset_dir))

    base_source = HuggingFaceDatasetSource(
        dataset_id=str(dataset_dir),
        split="test",
        kwargs={"load_from_disk": True},
    )
    rows_without_media = load_benchmark_dataset(
        spec=HuggingFaceDatasetSpec(name="toy", source=base_source),
        dataset_dir=None,
        logger=logging.getLogger(__name__),
    )
    assert "source_image" not in rows_without_media[0]

    rows_with_media = load_benchmark_dataset(
        spec=HuggingFaceDatasetSpec(
            name="toy",
            source=base_source,
            preserve_media_columns=("source_image",),
        ),
        dataset_dir=None,
        logger=logging.getLogger(__name__),
    )
    assert isinstance(rows_with_media[0]["source_image"], Image.Image)


def test_generation_phase_sends_prompt_only_samples_as_generate_image_requests(tmp_path: Path) -> None:
    cfg = load_launch_config(_write_launch_config(tmp_path), config_root=CONFIG_ROOT).runs[0]
    benchmark = _StaticBenchmark([{"sample_id": "t2i-1", "prompt": "a cat", "subset": "default"}])
    model = _RecordingModel()

    run_generation([cfg], factories=Factories(benchmark=lambda _run: benchmark, model=lambda _run: model))

    assert len(model.generate_batches) == 1
    assert len(model.edit_batches) == 0
    assert model.generate_batches[0][0].request_type == "generate_image"


def test_generation_phase_routes_edit_requests_to_edit_image(tmp_path: Path) -> None:
    cfg = load_launch_config(_write_launch_config(tmp_path), config_root=CONFIG_ROOT).runs[0]
    benchmark = _StaticBenchmark(
        [
            {
                "sample_id": "edit-1",
                "prompt": "make the sky blue",
                "subset": "default",
                "request_type": "edit_image",
                "conditioning_images": (
                    ConditioningImage(role="source", image=Image.new("RGB", (8, 8), color="gray")),
                ),
            }
        ]
    )
    model = _RecordingModel()

    run_generation([cfg], factories=Factories(benchmark=lambda _run: benchmark, model=lambda _run: model))

    assert len(model.generate_batches) == 0
    assert len(model.edit_batches) == 1
    assert model.edit_batches[0][0].request_type == "edit_image"
    assert model.edit_batches[0][0].primary_conditioning_image is not None


def test_generation_phase_fails_clearly_for_edit_requests_on_generate_only_model(tmp_path: Path) -> None:
    cfg = load_launch_config(_write_launch_config(tmp_path), config_root=CONFIG_ROOT).runs[0]
    benchmark = _StaticBenchmark(
        [
            {
                "sample_id": "edit-1",
                "prompt": "replace the cup with a vase",
                "subset": "default",
                "request_type": "edit_image",
                "conditioning_images": (
                    ConditioningImage(role="source", image=Image.new("RGB", (8, 8), color="gray")),
                ),
            }
        ]
    )

    with pytest.raises(RuntimeError, match="does not support image-edit requests"):
        run_generation(
            [cfg],
            factories=Factories(benchmark=lambda _run: benchmark, model=lambda _run: _GenerateOnlyModel()),
        )


def test_generation_phase_resolves_generated_image_dependencies_for_multiturn_edits(tmp_path: Path) -> None:
    cfg = load_launch_config(_write_launch_config(tmp_path), config_root=CONFIG_ROOT).runs[0]
    benchmark = _StaticBenchmark(
        [
            {
                "sample_id": "turn-1",
                "prompt": "add a vase",
                "subset": "default",
                "request_type": "edit_image",
                "conditioning_images": (
                    ConditioningImage(role="source", image=Image.new("RGB", (8, 8), color="gray")),
                ),
            },
            {
                "sample_id": "turn-2",
                "prompt": "remove it",
                "subset": "default",
                "request_type": "edit_image",
                "conditioning_images": (
                    ConditioningImage(role="previous", image=GeneratedImageRef(sample_id="turn-1")),
                ),
            },
        ]
    )
    model = _RecordingModel()

    run_generation([cfg], factories=Factories(benchmark=lambda _run: benchmark, model=lambda _run: model))

    assert len(model.edit_batches) == 2
    assert isinstance(model.edit_batches[0][0].primary_conditioning_image, Image.Image)
    dependency_payload = model.edit_batches[1][0].primary_conditioning_image
    assert isinstance(dependency_payload, str)
    assert Path(dependency_payload).exists()


def test_functional_pipeline_builds_multiturn_edit_chain_from_doc_to_generation_plan(tmp_path: Path) -> None:
    from img_eval.runtime_types import PreviousTurnOutput

    def _doc_to_generation_plan(doc: dict[str, object], **_: object) -> list[dict[str, object]]:
        prompts = [str(item) for item in cast(list[object], doc["turn_prompts"])]
        plan: list[dict[str, object]] = [{"prompt": prompts[0], "images": [doc["source_image"]]}]
        for prompt in prompts[1:]:
            plan.append({"prompt": prompt, "images": [PreviousTurnOutput()]})
        return plan

    spec = BenchmarkTaskSpec(
        name="toy_imgedit",
        yaml_path=tmp_path / "benchmark.yaml",
        dataset=HFDatasetConfig(path="dummy/dataset", split="test", preserve_media_columns=("source_image",)),
        doc_to_generation_plan=_doc_to_generation_plan,
        process_request=lambda *_args, **_kwargs: None,
        process_results=lambda *_args, **_kwargs: {},
        aggregate_results=lambda *_args, **_kwargs: {},
        benchmark_args={},
    )
    pipeline = FunctionalBenchmarkPipeline(
        dataset_dir=None,
        spec=spec,
        benchmark_args={},
        model_name="instruct_pix2pix",
        dataset_limit=-1,
        images_per_prompt=1,
        preferred_output_format="png",
        eval_random_sample=False,
    )
    pipeline._rows = [
        {
            "turn_prompts": ["add a vase", "make it blue"],
            "source_image": Image.new("RGB", (8, 8), color="white"),
            "subset": "toy",
        }
    ]

    generation_plan = pipeline.build_generation_plan()
    samples = generation_plan.subset_to_samples["toy"]

    assert len(samples) == 2
    assert samples[0]["request_type"] == "edit_image"
    assert isinstance(cast(tuple[ConditioningImage, ...], samples[0]["conditioning_images"])[0].image, Image.Image)
    assert isinstance(
        cast(tuple[ConditioningImage, ...], samples[1]["conditioning_images"])[0].image, GeneratedImageRef
    )


def test_imgedit_benchmark_is_discoverable_with_media_preservation() -> None:
    assert "imgedit" in list_benchmarks()
    spec = get_benchmark_spec("imgedit")
    assert spec.doc_to_generation_plan is not None
    assert spec.dataset.preserve_media_columns == ("source_image",)


def test_imgedit_hooks_return_generation_plan_for_single_and_multi_turn_docs() -> None:
    from img_eval.runtime_types import PreviousTurnOutput

    spec = get_benchmark_spec("imgedit")
    assert spec.doc_to_generation_plan is not None

    single_turn_doc = {
        "subset": "add",
        "suite": "basic",
        "turn_prompts": ["add a cup"],
        "source_image": Image.new("RGB", (8, 8), color="blue"),
        "judge_prompt_template": "Rate this edit: <edit_prompt>",
    }

    single_plan = spec.doc_to_generation_plan(single_turn_doc)
    assert isinstance(single_plan, list)
    assert len(single_plan) == 1
    assert single_plan[0]["prompt"] == "add a cup"
    assert isinstance(single_plan[0]["images"][0], Image.Image)

    multi_turn_doc = {
        "subset": "content_memory",
        "suite": "multiturn",
        "turn_prompts": ["add a cup", "remove it"],
        "source_image": Image.new("RGB", (8, 8), color="blue"),
        "judge_prompt_template": "",
    }

    multi_plan = spec.doc_to_generation_plan(multi_turn_doc)
    assert isinstance(multi_plan, list)
    assert len(multi_plan) == 2
    assert multi_plan[0]["prompt"] == "add a cup"
    assert isinstance(multi_plan[0]["images"][0], Image.Image)
    assert multi_plan[1]["prompt"] == "remove it"
    assert isinstance(multi_plan[1]["images"][0], PreviousTurnOutput)


def test_imgedit_multiturn_process_request_and_results_use_manual_flow() -> None:
    spec = get_benchmark_spec("imgedit")
    assert spec.process_request is not None
    assert spec.process_results is not None

    multi_turn_doc = {
        "subset": "content_memory",
        "suite": "multiturn",
        "turn_prompts": ["add a cup", "remove it"],
        "source_image": Image.new("RGB", (8, 8), color="blue"),
        "judge_prompt_template": "",
    }

    assert spec.process_request(multi_turn_doc, ["a.png", "b.png"]) is None
    result = spec.process_results(
        multi_turn_doc,
        results=[],
    )
    assert result["manual_review_required"] is True


def test_risebench_benchmark_is_discoverable_with_required_media_columns() -> None:
    assert "risebench" in list_benchmarks()
    spec = get_benchmark_spec("risebench")
    assert spec.doc_to_generation_plan is not None
    assert spec.dataset.preserve_media_columns == ("source_image", "reference_image")


def test_risebench_hooks_cover_temporal_and_logical_branches() -> None:
    spec = get_benchmark_spec("risebench")
    assert spec.doc_to_generation_plan is not None
    assert spec.process_request is not None

    temporal_doc = {
        "subset": "temporal_reasoning",
        "prompt": "Draw what it will look like one year later.",
        "source_image": Image.new("RGB", (8, 8), color="white"),
        "reference": "A rotten banana.",
        "consistency_prompt": "Evaluate consistency.",
        "reasoning_prompt": "Evaluate reasoning.",
        "quality_prompt": "Evaluate quality.",
        "consistency_ref_key": "source_image",
        "reasoning_ref_key": "source_image",
        "eval_temperature": 0.0,
    }
    plan = spec.doc_to_generation_plan(temporal_doc)
    assert isinstance(plan, list)
    assert len(plan) == 1
    assert plan[0]["prompt"] == temporal_doc["prompt"]
    assert isinstance(plan[0]["images"][0], Image.Image)
    temporal_requests = spec.process_request(temporal_doc, ["edited.png"])
    assert isinstance(temporal_requests, list)
    assert len(temporal_requests) == 3
    assert all(isinstance(request["messages"], list) for request in temporal_requests)

    logical_doc = {
        "subset": "logical_reasoning",
        "prompt": "Solve the puzzle.",
        "source_image": Image.new("RGB", (8, 8), color="white"),
        "reference_txt": "A square.",
        "consistency_prompt": "Evaluate consistency.",
        "reasoning_prompt": "Evaluate reasoning.",
        "quality_prompt": "",
        "consistency_ref_key": "source_image",
        "reasoning_ref_key": "",
        "eval_temperature": 0.0,
    }
    logical_requests = spec.process_request(logical_doc, ["logical.png"])
    assert isinstance(logical_requests, list)
    assert len(logical_requests) == 2


def test_risebench_process_request_returns_empty_without_prompts() -> None:
    spec = get_benchmark_spec("risebench")
    assert spec.process_request is not None
    doc_without_prompts = {
        "subset": "logical_reasoning",
        "prompt": "Solve the puzzle.",
        "source_image": Image.new("RGB", (8, 8), color="white"),
    }
    # Without pre-computed prompt columns, process_request returns no requests.
    requests = spec.process_request(doc_without_prompts, ["logical.png"])
    assert requests == []


def test_risebench_process_results_matches_official_weighting() -> None:
    spec = get_benchmark_spec("risebench")
    assert spec.process_results is not None
    assert spec.aggregate_results is not None

    temporal_doc = {
        "subset": "temporal_reasoning",
        "prompt": "Draw what it will look like one year later.",
        "reference": "A rotten banana.",
        "consistency_prompt": "consistency",
        "reasoning_prompt": "reasoning",
        "quality_prompt": "quality",
        "consistency_weight": 0.3,
        "reasoning_weight": 0.5,
        "quality_weight": 0.2,
        "is_binary_score": False,
    }
    row = spec.process_results(
        temporal_doc,
        results=["Final Score: 5", "Final Score: 4", "Final Score: 3"],
    )
    # gpt_eval.py:287-299: 0.3 * consistency + 0.5 * reasoning + 0.2 * plausibility; the sample is not complete
    # (overall_score is its completion, which Accuracy averages).
    assert row["score"] == pytest.approx(4.1)
    assert row["score_percentage"] == pytest.approx(77.5)
    assert row["overall_score"] == 0.0

    logical_doc = {
        "subset": "logical_reasoning",
        "prompt": "Solve the puzzle.",
        "consistency_prompt": "consistency",
        "reasoning_prompt": "reasoning",
        "quality_prompt": "",
        "consistency_weight": 0.3,
        "reasoning_weight": 0.7,
        "quality_weight": 0.0,
        "is_binary_score": True,
    }
    logical_row = spec.process_results(
        logical_doc,
        results=["Final Score: 1", "Final Score: 0"],
    )
    summary = spec.aggregate_results([row, logical_row])
    assert logical_row["appr_consistency"] == 5
    assert logical_row["reasoning"] == 1
    assert logical_row["score"] == pytest.approx(1.1)  # 0.3 * 5 + 0.7 * 1, halved for reasoning 1
    assert summary["num_scored"] == 2
    assert "temporal_reasoning" in summary["category_scores"]


def test_instruct_pix2pix_model_config_loads() -> None:
    config_path = CONFIG_ROOT / "models" / "instruct_pix2pix.yaml"

    launch_cfg = PipelineRunFileConfig.model_validate(load_yaml(config_path))
    generation_cfg = launch_cfg.generation
    model_extra = cast(dict[str, object], generation_cfg.model_extra)

    assert config_path.is_file()
    assert generation_cfg.model_name == "instruct_pix2pix"
    assert generation_cfg.model_path == "timbrooks/instruct-pix2pix"
    assert model_extra["image_guidance_scale"] == 1.0
