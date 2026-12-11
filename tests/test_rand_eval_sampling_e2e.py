"""`evaluation.eval_random_sample`: false scores every image of a prompt, true one image drawn at random."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, cast

from PIL import Image

from img_eval.benchmarks.functional import FunctionalBenchmarkPipeline
from img_eval.benchmarks.manager import BenchmarkTaskSpec, HFDatasetConfig
from img_eval.utils.images import generated_image_filename


def _doc_to_prompt(doc: dict[str, Any], **_: Any) -> list[dict[str, Any]]:
    return [{"prompt": str(doc["prompt"])}]


def _process_request(doc: dict[str, Any], image_paths: list[str], **_: Any) -> dict[str, Any]:
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_path", "image_path": image_paths[0]},
                    {"type": "text", "text": "binary score"},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 8,
    }


def _process_results(doc: dict[str, Any], results: list[Any] | None = None, **_: Any) -> dict[str, Any]:
    return {"num_results": len(results or [])}


def _aggregate_results(results: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
    return {"overall_score": float(sum(row["num_results"] for row in results))}


def _build_pipeline(tmp_path: Path, *, eval_random_sample: bool) -> FunctionalBenchmarkPipeline:
    spec = BenchmarkTaskSpec(
        name="eval_random_sample_smoke",
        yaml_path=tmp_path / "benchmark.yaml",
        dataset=HFDatasetConfig(path="dummy/dataset", split="test"),
        doc_to_generation_plan=_doc_to_prompt,
        process_request=_process_request,
        process_results=_process_results,
        aggregate_results=_aggregate_results,
        benchmark_args={},
    )
    pipeline = FunctionalBenchmarkPipeline(
        dataset_dir=None,
        spec=spec,
        benchmark_args={},
        model_name="flux",
        dataset_limit=-1,
        images_per_prompt=4,
        preferred_output_format="png",
        eval_random_sample=eval_random_sample,
    )
    pipeline._rows = [{"prompt": "A red apple on desk"}]
    return pipeline


def _write_all_sample_images(image_dir: Path, sample_id: str, count: int) -> None:
    image_dir.mkdir(parents=True, exist_ok=True)
    for sample_index in range(count):
        image_path = image_dir / generated_image_filename(
            prompt_id=sample_id,
            sample_index=sample_index,
            output_format="png",
        )
        Image.new("RGB", (8, 8), color="white").save(image_path)


def test_eval_random_sample_false_scores_all_samples(tmp_path: Path) -> None:
    pipeline = _build_pipeline(tmp_path, eval_random_sample=False)
    dataset = pipeline.load_dataset()
    sample_id = str(dataset.samples[0]["sample_id"])
    image_dir = tmp_path / "images"
    _write_all_sample_images(image_dir, sample_id=sample_id, count=4)

    request_bundle = pipeline.build_evaluation_requests(
        dataset=dataset,
        image_dir=str(image_dir),
        scorer=cast(Any, object()),
    )

    assert len(request_bundle.requests) == 4
    sample_indices = {request.request_id.split(":")[2] for request in request_bundle.requests}
    assert sample_indices == {"000", "001", "002", "003"}

    doc_payload = request_bundle.request_metadata["doc_payloads"][0]
    assert len(doc_payload["image_paths_by_sample"]) == 4
    assert len(doc_payload["image_paths"]) == 4


def test_eval_random_sample_true_scores_one_random_sample_per_prompt(tmp_path: Path) -> None:
    pipeline = _build_pipeline(tmp_path, eval_random_sample=True)
    dataset = pipeline.load_dataset()
    sample_id = str(dataset.samples[0]["sample_id"])
    image_dir = tmp_path / "images"
    _write_all_sample_images(image_dir, sample_id=sample_id, count=4)

    random.seed(7)
    expected_index = random.randrange(4)
    random.seed(7)
    request_bundle = pipeline.build_evaluation_requests(
        dataset=dataset,
        image_dir=str(image_dir),
        scorer=cast(Any, object()),
    )

    assert len(request_bundle.requests) == 1
    doc_payload = request_bundle.request_metadata["doc_payloads"][0]
    assert len(doc_payload["image_paths_by_sample"]) == 1
    assert len(doc_payload["image_paths"]) == 1
    assert doc_payload["image_paths"][0].endswith(f"-{expected_index}.png")
