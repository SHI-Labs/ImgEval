"""The judge or reward model starts only for a benchmark that has a request for it.

A judge server or a reward model takes minutes to start, and a benchmark can have nothing to score (documents that
are generated and not judged, like ImgEdit's multi-turn suite). So a benchmark's requests are built first, and the
scorer starts when the first benchmark of the launch file has one; what it then receives is unchanged.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from img_eval.benchmarks.base import (
    BaseImageBenchmark,
    BenchmarkDataset,
    BenchmarkEvaluationArtifacts,
    BenchmarkEvaluationRequests,
)
from img_eval.config import RunConfig, load_launch_config
from img_eval.evaluators.mllm.base import BaseScorer, ScoringRequest, ScoringResponse
from img_eval.pipeline.evaluation import run_evaluation
from img_eval.pipeline.runtime import Factories
from tests.golden_support import CONFIG_ROOT, GOLDEN_DIR, fake_judge_server, run_cli, write_launch

# A benchmark whose documents are generated and not judged: process_request builds no request.
_NOT_JUDGED_YAML = """
benchmark: not_judged
dataset:
  path: json
  split: train
  kwargs:
    data_files: data.jsonl
doc_to_generation_plan: !function utils.doc_to_generation_plan
process_request: !function utils.process_request
process_results: !function utils.process_results
aggregate_results: !function utils.aggregate_results
"""
_NOT_JUDGED_UTILS = '''
def doc_to_generation_plan(doc):
    return [{"prompt": doc["prompt"], "images": []}]


def process_request(doc, image_paths):
    return None


def process_results(doc, results=None):
    return {"num_requests": len(results or [])}


def aggregate_results(results):
    return {"overall_score": None, "num_judge_requests": sum(result["num_requests"] for result in results)}
'''


def _benchmark_paths(tmp_path: Path) -> dict[str, str]:
    bench = tmp_path / "benchmarks" / "not_judged"
    bench.mkdir(parents=True)
    (bench / "benchmark.yaml").write_text(_NOT_JUDGED_YAML, encoding="utf-8")
    (bench / "utils.py").write_text(_NOT_JUDGED_UTILS, encoding="utf-8")
    rows = [{"prompt": f"prompt {index}"} for index in range(3)]
    (bench / "data.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return {"IMG_EVAL_BENCHMARK_PATHS": os.pathsep.join([str(bench.parent), str(GOLDEN_DIR / "benchmarks")])}


def _summary(tmp_path: Path, benchmark: str) -> dict:
    path = tmp_path / "out" / "runs" / "dummy" / "none" / benchmark / "eval" / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_benchmark_without_requests_does_not_start_the_judge(tmp_path: Path) -> None:
    """A local judge (a vLLM server, which this CPU environment cannot even start) is configured and never needed."""
    launch = write_launch(
        tmp_path,
        ["    mllm_as_judge_config:", "      config_path: judge_local.yaml"],
        benchmarks="not_judged",
        images_per_prompt=1,
    )
    proc = run_cli(launch, _benchmark_paths(tmp_path))

    assert "[EVALUATION] No scoring requests: the judge is not started" in proc.stderr
    assert "Initializing judge" not in proc.stderr
    summary = _summary(tmp_path, "not_judged")
    assert (summary["num_evaluated"], summary["num_judge_requests"]) == (3, 0)


@pytest.mark.parametrize("benchmarks", ["not_judged, golden_t2i", "golden_t2i, not_judged"])
def test_the_judge_starts_once_for_the_first_benchmark_with_requests(tmp_path: Path, benchmarks: str) -> None:
    with fake_judge_server() as judge:
        judge_config = judge.write_config(tmp_path / "judge_fake.yaml", batch_size=4)
        launch = write_launch(
            tmp_path, ["    mllm_as_judge_config:", f"      config_path: {judge_config}"], benchmarks=benchmarks
        )
        proc = run_cli(launch, _benchmark_paths(tmp_path))
        requests = judge.request_snapshot()

    log = proc.stderr
    assert log.count("[EVALUATION] Initializing judge") == 1
    started = log.index("[EVALUATION] Initializing judge")
    assert log.index("[EVALUATION] START model=dummy benchmark=golden_t2i") < started
    if benchmarks.startswith("not_judged"):
        # Nothing to send yet: the judge waits for the benchmark that needs it.
        assert log.index("[EVALUATION] No scoring requests: the judge is not started") < started
    else:
        assert "[EVALUATION] No scoring requests\n" in log and "is not started" not in log
    # golden_t2i's requests, as the golden judge run sends them: one per image (4 prompts, 2 images each).
    expected = json.loads((GOLDEN_DIR / "expected" / "judge_requests.json").read_text(encoding="utf-8"))
    assert requests == [request for request in expected if "matches the prompt" in request["text_head"]]
    assert len(requests) == 8
    assert _summary(tmp_path, "golden_t2i")["num_judge_requests"] == 8
    assert _summary(tmp_path, "not_judged")["num_judge_requests"] == 0


class _Benchmark(BaseImageBenchmark):
    """Builds ``num_requests`` requests and records which kind of scorer each call was to build them for."""

    name = "wise"

    def __init__(self, num_requests: int) -> None:
        super().__init__(dataset_dir=None)
        self.num_requests = num_requests
        self.built_for: list[str] = []
        self.scored: list[str] = []

    def load_dataset(self) -> BenchmarkDataset:
        return BenchmarkDataset(samples=[])

    def build_evaluation_requests(self, dataset, image_dir, scorer) -> BenchmarkEvaluationRequests:
        kind = "reward" if scorer.is_reward_scorer else "judge"
        self.built_for.append(kind)
        requests = [ScoringRequest(request_id=f"{kind}-{i}", payload={}) for i in range(self.num_requests)]
        return BenchmarkEvaluationRequests(
            requests=requests, request_metadata={}, num_expected_samples=self.num_requests, num_missing_images=0
        )

    def build_evaluation_artifacts(self, dataset, request_bundle, responses, scorer) -> BenchmarkEvaluationArtifacts:
        self.scored = [response.request_id for response in responses]
        return BenchmarkEvaluationArtifacts(summary={"benchmark": self.name})


class _Scorer(BaseScorer):
    def __init__(self, reward: bool) -> None:
        self.is_reward_scorer = reward

    def generate_batch(self, requests, progress=None) -> list[ScoringResponse]:
        return [ScoringResponse(request_id=request.request_id, text="ok") for request in requests]


def _judge_run(tmp_path: Path) -> RunConfig:
    launch = write_launch(tmp_path, ["    mllm_as_judge_config:", "      config_path: judge_shared.yaml"], "wise")
    return load_launch_config(launch, config_root=CONFIG_ROOT).runs[0]


def test_no_request_no_scorer(tmp_path: Path) -> None:
    benchmark = _Benchmark(num_requests=0)
    never = Factories(benchmark=lambda _run: benchmark, scorer=lambda _run: pytest.fail("the scorer must not start"))
    run_evaluation([_judge_run(tmp_path)], factories=never)
    assert benchmark.built_for == ["judge"] and benchmark.scored == []


def test_the_started_scorer_receives_the_requests_built_for_its_kind(tmp_path: Path) -> None:
    """The launch file names a judge, so the requests are first built for one. A scorer factory that builds a reward
    scorer all the same (only code can do that) gets the requests a reward scorer gets."""
    starts: list[bool] = []

    def factories(benchmark: _Benchmark, reward: bool) -> Factories:
        return Factories(benchmark=lambda _run: benchmark, scorer=lambda _run: starts.append(reward) or _Scorer(reward))

    cfg = _judge_run(tmp_path)
    judged = _Benchmark(num_requests=2)
    run_evaluation([cfg], factories=factories(judged, reward=False))
    assert judged.built_for == ["judge"] and judged.scored == ["judge-0", "judge-1"]

    rewarded = _Benchmark(num_requests=2)
    run_evaluation([cfg], factories=factories(rewarded, reward=True))
    assert rewarded.built_for == ["judge", "reward"] and rewarded.scored == ["reward-0", "reward-1"]
    assert starts == [False, True]
