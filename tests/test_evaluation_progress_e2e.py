from __future__ import annotations

import logging
import os
import re
import types
from contextlib import contextmanager
from pathlib import Path

from img_eval.benchmarks.base import (
    BaseImageBenchmark,
    BenchmarkDataset,
    BenchmarkEvaluationArtifacts,
    BenchmarkEvaluationRequests,
)
from img_eval.config import load_launch_config
from img_eval.evaluators.mllm.base import ScoringRequest, ScoringResponse
from img_eval.pipeline.evaluation import _judge_response_log_env, run_evaluation
from img_eval.pipeline.runtime import Factories
from img_eval.utils import progress as progress_module
from tests.golden_support import CONFIG_ROOT


class _EvaluationProgressBenchmark(BaseImageBenchmark):
    name = "wise"
    requires_mllm_scorer = True

    def __init__(self, request_count: int) -> None:
        super().__init__(dataset_dir=None)
        self.request_count = int(request_count)
        self.last_response_count = 0

    def load_dataset(self) -> BenchmarkDataset:
        return BenchmarkDataset(samples=[])

    def build_evaluation_requests(
        self,
        dataset: BenchmarkDataset,
        image_dir: str,
        scorer,
    ) -> BenchmarkEvaluationRequests:
        requests = [
            ScoringRequest(
                request_id=f"request-{idx}",
                payload={"messages": [{"role": "user", "content": "score this image"}]},
            )
            for idx in range(self.request_count)
        ]
        return BenchmarkEvaluationRequests(
            requests=requests,
            request_metadata={},
            num_expected_samples=self.request_count,
            num_missing_images=0,
        )

    def build_evaluation_artifacts(
        self,
        dataset: BenchmarkDataset,
        request_bundle: BenchmarkEvaluationRequests,
        responses: list[ScoringResponse],
        scorer,
    ) -> BenchmarkEvaluationArtifacts:
        self.last_response_count = len(responses)
        return BenchmarkEvaluationArtifacts(summary={"benchmark": self.name, "num_evaluated": len(responses)})


class _RecordingStageProgress:
    def __init__(self) -> None:
        self.updates: list[int] = []
        self.messages: list[str] = []

    def update(self, advance: int = 1, message: str | None = None) -> None:
        self.updates.append(int(advance))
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
        assert stage == "evaluation"
        self.stage_total = total
        self.stage_unit = unit
        yield self.stage_progress


class _FakeScorer:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def generate_batch(self, requests: list[ScoringRequest], progress=None) -> list[ScoringResponse]:
        self.batch_sizes.append(len(requests))
        if progress is not None:
            for _ in requests:
                progress.update()
        return [ScoringResponse(request_id=request.request_id, text="ok", score=1.0) for request in requests]


def test_evaluation_progress_updates_incrementally(tmp_path: Path) -> None:

    launch_path = tmp_path / "launch.yaml"
    output_dir = tmp_path / "outputs"
    launch_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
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

    request_count = 40
    benchmark = _EvaluationProgressBenchmark(request_count=request_count)
    reporter = _RecordingReporter()
    scorer = _FakeScorer()

    summary = run_evaluation(
        [cfg],
        factories=Factories(
            benchmark=lambda _run: benchmark, reporter=lambda *_args: reporter, scorer=lambda _run: scorer
        ),
    )[cfg.benchmark]

    assert summary["num_evaluated"] == request_count
    assert benchmark.last_response_count == request_count
    assert reporter.stage_total == request_count
    assert reporter.stage_unit == "request"
    assert sum(reporter.stage_progress.updates) == request_count
    assert len(reporter.stage_progress.updates) > 1
    assert scorer.batch_sizes == [request_count]


def test_judge_response_log_env_sets_expected_path(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("IMG_EVAL_JUDGE_RESPONSE_LOG", raising=False)

    output_dir = tmp_path / "eval"
    with _judge_response_log_env(str(output_dir), enabled=True):
        assert Path(os.environ["IMG_EVAL_JUDGE_RESPONSE_LOG"]) == output_dir / "judge_responses.jsonl"

    assert "IMG_EVAL_JUDGE_RESPONSE_LOG" not in os.environ


class _LineHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def test_plain_log_progress_reports_slow_stages_at_least_every_five_minutes(monkeypatch) -> None:
    # Non-TTY progress logging reports periodic heartbeats so slow models do not appear hung.
    clock = [0.0]
    monkeypatch.setattr(progress_module, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    handler = _LineHandler()
    log = logging.getLogger("test_plain_log_progress")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    try:
        reporter = progress_module.ProgressReporter(use_tqdm=False, log=log)
        with reporter.stage("generation", total=1000, unit="image") as stage:
            for _ in range(10):
                clock[0] += 900.0
                stage.update()
            for _ in range(200):
                clock[0] += 0.1
                stage.update()
    finally:
        log.removeHandler(handler)

    logged_counts = [int(m.group(1)) for m in map(re.compile(r"PROGRESS: (\d+)/1000").search, handler.lines) if m]
    assert logged_counts == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 110, 210]
    assert handler.lines[-1].startswith("[GENERATION] DONE: 210/1000")
