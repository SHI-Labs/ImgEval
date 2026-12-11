"""Base abstractions for benchmark plugins."""

from __future__ import annotations

import abc
import math
import os
import random
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeAlias, cast

from img_eval.evaluators.mllm.base import BaseScorer, ScoringRequest, ScoringResponse
from img_eval.runtime_types import ConditioningImage, GenerationRequestType
from img_eval.utils.io import dump_json, dump_jsonl, ensure_dir

GenerationItem: TypeAlias = dict[str, Any]


def item_sample_id(item: GenerationItem) -> str:
    return str(item.get("sample_id", "")).strip()


def item_prompt(item: GenerationItem) -> str:
    return str(item.get("prompt", "")).strip()


def item_subset(item: GenerationItem, default_subset: str = "default") -> str:
    token = str(item.get("subset", default_subset)).strip()
    return token or default_subset or "default"


def item_request_type(item: GenerationItem) -> GenerationRequestType:
    return cast(GenerationRequestType, str(item.get("request_type", "generate_image")).strip() or "generate_image")


def item_conditioning_images(item: GenerationItem) -> tuple[ConditioningImage, ...]:
    return cast(tuple[ConditioningImage, ...], item.get("conditioning_images", ()))


def item_metadata(item: GenerationItem) -> dict[str, Any]:
    return cast(dict[str, Any], item.get("metadata", {}))


def is_scored(result: Any) -> bool:
    """Whether a document's result holds a score: ``process_results`` did not return ``overall_score: None`` for it."""
    if isinstance(result, dict):
        return result.get("overall_score", True) is not None
    return result is not None


def coverage_note(summary: dict[str, Any]) -> str:
    """For the line that ends an evaluation: the coverage, when the summary has one below 100%.

    The percentage is rounded down, so that an incomplete run never reads as 100%.
    """
    coverage, expected = summary.get("coverage"), summary.get("num_expected_samples")
    if isinstance(coverage, bool) or not isinstance(coverage, int | float) or coverage >= 1:
        return ""
    if isinstance(expected, bool) or not isinstance(expected, int):
        return ""
    to_score = expected - summary.get("num_not_judged", 0)
    percent = math.floor(coverage * 1000) / 10
    return f" coverage={percent}% ({round(coverage * to_score)} of {to_score} documents scored)"


@dataclass
class BenchmarkDataset:
    """Normalized benchmark dataset consumed by generation/evaluation stages."""

    samples: list[GenerationItem] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationPlan:
    """Generation plan grouped by benchmark subset."""

    subset_to_samples: dict[str, list[GenerationItem]]


@dataclass
class BenchmarkEvaluationRequests:
    """Standardized request bundle produced by benchmark evaluation planning."""

    requests: list[ScoringRequest]
    request_metadata: dict[str, Any]
    num_expected_samples: int
    num_missing_images: int = 0


@dataclass
class PreparedBenchmarkEvaluation:
    """Prepared dataset + request bundle used by evaluation execution."""

    dataset: BenchmarkDataset
    request_bundle: BenchmarkEvaluationRequests


@dataclass
class BenchmarkEvaluationArtifacts:
    """Standardized benchmark evaluation artifacts for shared output writing."""

    summary: dict[str, Any]
    json_outputs: dict[str, Any] = field(default_factory=dict)
    jsonl_outputs: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


class BaseImageBenchmark(abc.ABC):
    """Abstract benchmark plugin interface with standardized prompt/image flow."""

    name: str
    requires_mllm_scorer: bool = False

    def __init__(self, dataset_dir: str | None) -> None:
        self.dataset_dir = dataset_dir

    def ensure_dataset(self) -> None:
        """Ensure benchmark dataset is available locally.

        Default implementation is a no-op for benchmarks without managed datasets.
        """

    @abc.abstractmethod
    def load_dataset(self) -> BenchmarkDataset:
        """Load benchmark samples from a canonical dataset source."""

    @abc.abstractmethod
    def build_evaluation_requests(
        self,
        dataset: BenchmarkDataset,
        image_dir: str,
        scorer: BaseScorer | None,
    ) -> BenchmarkEvaluationRequests:
        """Build benchmark evaluation requests from generated images and dataset samples."""

    @abc.abstractmethod
    def build_evaluation_artifacts(
        self,
        dataset: BenchmarkDataset,
        request_bundle: BenchmarkEvaluationRequests,
        responses: list[ScoringResponse],
        scorer: BaseScorer | None,
    ) -> BenchmarkEvaluationArtifacts:
        """Build benchmark-specific outputs from scorer responses."""

    def build_generation_plan(self) -> GenerationPlan:
        """Build prompt plan consumed by generation stage."""
        return GenerationPlan(subset_to_samples={})

    def prepare_evaluation(
        self,
        image_dir: str,
        scorer: BaseScorer | None,
    ) -> PreparedBenchmarkEvaluation:
        """Prepare dataset and scoring requests before scoring."""
        if self.requires_mllm_scorer and scorer is None:
            raise ValueError(f"{self.name} requires an MLLM scorer. Received scorer=None")

        dataset = self.load_dataset()
        # Seed global random before planning so hooks and eval_random_sample agree across ranks.
        random.seed(int(os.environ.get("IMG_EVAL_RANDOM_SEED", "0")))
        request_bundle = self.build_evaluation_requests(dataset=dataset, image_dir=image_dir, scorer=scorer)
        return PreparedBenchmarkEvaluation(dataset=dataset, request_bundle=request_bundle)

    def evaluate_prepared_with_responses(
        self,
        prepared: PreparedBenchmarkEvaluation,
        output_dir: str,
        scorer: BaseScorer | None,
        responses: list[ScoringResponse],
    ) -> dict[str, Any]:
        """Write benchmark outputs from precomputed response objects."""
        request_bundle = prepared.request_bundle
        request_count = len(request_bundle.requests)
        if request_count != len(responses):
            raise ValueError(
                f"{self.name} expected {request_count} responses, but received {len(responses)} "
                "while finalizing evaluation outputs."
            )

        try:
            artifacts = self.build_evaluation_artifacts(
                dataset=prepared.dataset,
                request_bundle=request_bundle,
                responses=responses,
                scorer=scorer,
            )
            normalized_summary = self._with_common_summary_fields(
                summary=artifacts.summary,
                request_bundle=request_bundle,
                num_responses=len(responses),
            )
            artifacts.summary = normalized_summary
            artifacts.json_outputs["summary.json"] = normalized_summary
            self._write_evaluation_artifacts(output_dir=output_dir, artifacts=artifacts)
            return normalized_summary
        except Exception as exc:
            self._write_evaluation_failure_artifact(
                output_dir=output_dir,
                request_bundle=request_bundle,
                num_responses=len(responses),
                exc=exc,
            )
            raise

    def _with_common_summary_fields(
        self,
        summary: dict[str, Any],
        request_bundle: BenchmarkEvaluationRequests,
        num_responses: int,
    ) -> dict[str, Any]:
        normalized = dict(summary)
        normalized.setdefault("benchmark", self.name)
        normalized.setdefault("num_expected_samples", request_bundle.num_expected_samples)
        normalized.setdefault("num_evaluated", num_responses)
        normalized.setdefault("num_missing_images", request_bundle.num_missing_images)
        return normalized

    def _evaluation_output_dir(self, output_dir: str) -> Path:
        return ensure_dir(Path(output_dir))

    @staticmethod
    def _json_safe_payload(value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return repr(value)  # NaN or infinity, which JSON cannot hold
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {str(key): BaseImageBenchmark._json_safe_payload(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [BaseImageBenchmark._json_safe_payload(item) for item in value]
        return repr(value)

    def _write_evaluation_failure_artifact(
        self,
        output_dir: str,
        request_bundle: BenchmarkEvaluationRequests,
        num_responses: int,
        exc: Exception,
    ) -> None:
        eval_root = self._evaluation_output_dir(output_dir=output_dir)
        debug_payload = getattr(exc, "debug_payload", None)
        if not isinstance(debug_payload, dict):
            debug_payload = None

        payload = {
            "benchmark": self.name,
            "error_type": exc.__class__.__name__,
            "error_message": str(exc),
            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            "num_expected_samples": request_bundle.num_expected_samples,
            "num_missing_images": request_bundle.num_missing_images,
            "num_requests": len(request_bundle.requests),
            "num_responses": num_responses,
            "hook_debug": self._json_safe_payload(debug_payload),
        }
        dump_json(eval_root / "debug_failure.json", payload)

    def _write_evaluation_artifacts(self, output_dir: str, artifacts: BenchmarkEvaluationArtifacts) -> None:
        eval_root = self._evaluation_output_dir(output_dir=output_dir)
        # Write per-doc results first so a summary always has matching results.
        for filename, rows in sorted(artifacts.jsonl_outputs.items()):
            dump_jsonl(eval_root / filename, rows)
        for filename, payload in sorted(artifacts.json_outputs.items()):
            dump_json(eval_root / filename, payload)
