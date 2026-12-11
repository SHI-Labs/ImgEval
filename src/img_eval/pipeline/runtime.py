"""Runtime factories and shared model, benchmark, scorer and progress resources."""

from __future__ import annotations

import gc
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType
from typing import TYPE_CHECKING, Generic, TypeVar

from img_eval.benchmarks.base import BaseImageBenchmark
from img_eval.benchmarks.functional import FunctionalBenchmarkPipeline
from img_eval.benchmarks.manager import get_benchmark_spec
from img_eval.cli_paths import model_file, run_bundle_dir
from img_eval.config import RunConfig
from img_eval.evaluators.backends.factory import build_reward_backend
from img_eval.evaluators.mllm.base import BaseScorer
from img_eval.evaluators.mllm.evaluator import MLLMJudgeEvaluator
from img_eval.evaluators.mllm.openai_judge import OpenAIJudge
from img_eval.evaluators.reward_adapter import RewardModelEvaluator
from img_eval.evaluators.reward_factory import build_reward_model
from img_eval.inference.base import BaseImageModel
from img_eval.inference.factory import build_t2i_model
from img_eval.utils.io import dump_json
from img_eval.utils.progress import ProgressReporter

if TYPE_CHECKING:
    from img_eval.utils.distributed import DistributedContext

logger = logging.getLogger(__name__)

T = TypeVar("T")


def check_run_bundle_model(run: RunConfig, record: bool) -> None:
    """Reject run bundles whose recorded model path differs from this run's.

    Directory names use only the final segment of ``model_path``, which different paths may share.
    When ``record`` is true, write the full path if no model record exists.
    """
    path = model_file(run)
    if path.is_file():
        recorded = json.loads(path.read_text(encoding="utf-8")).get("model_path")
        if isinstance(recorded, str) and recorded.rstrip("/") != run.model_path.rstrip("/"):
            raise RuntimeError(
                f"{run_bundle_dir(run)} holds the outputs of model_path={recorded!r}, not {run.model_path!r} "
                "(run directories are named after the last part of model_path). Give this model another "
                "model_name, or use another output_dir."
            )
    elif record:
        dump_json(path, {"model_name": run.model_name, "model_path": run.model_path})


def build_benchmark(run: RunConfig) -> BaseImageBenchmark:
    return FunctionalBenchmarkPipeline(
        spec=get_benchmark_spec(run.benchmark),
        dataset_dir=run.dataset_dir,
        benchmark_args=run.benchmark_args,
        model_name=run.model_name,
        dataset_limit=run.dataset_limit,
        images_per_prompt=run.images_per_prompt,
        preferred_output_format=run.output_format,
        eval_random_sample=run.eval_random_sample,
    )


def build_scorer(run: RunConfig) -> BaseScorer:
    """The run's MLLM judge or reward model (a local judge starts its vLLM server here)."""
    if run.evaluator == "mllm_as_judge" and run.mllm_as_judge is not None:
        return MLLMJudgeEvaluator(OpenAIJudge(run.mllm_as_judge))
    if run.evaluator == "reward_model" and run.reward_model is not None:
        backend = build_reward_backend(run.reward_model)
        try:
            reward_model = build_reward_model(run.reward_model, backend=backend)
        except BaseException:  # a started backend (e.g. a local vLLM server) must not outlive a failed build
            backend.close()
            raise
        return RewardModelEvaluator(
            backend=backend, reward_model=reward_model,
            parse_retry_max_rounds=run.reward_model.parse_retry_max_rounds,
        )
    raise ValueError(f"Run for {run.benchmark} has no usable evaluator (evaluator={run.evaluator!r})")


def build_reporter(_run: RunConfig, distributed: DistributedContext) -> ProgressReporter:
    """Progress for the main process; other distributed workers report nothing."""
    if distributed.enabled and not distributed.is_main_process:
        quiet = logging.getLogger(f"{__name__}.silent_worker")
        quiet.setLevel(logging.CRITICAL + 1)
        return ProgressReporter(use_tqdm=False, log=quiet)
    return ProgressReporter()


@dataclass(frozen=True)
class Factories:
    """Factories for the resources a pipeline phase builds."""

    model: Callable[[RunConfig], BaseImageModel] = build_t2i_model
    benchmark: Callable[[RunConfig], BaseImageBenchmark] = build_benchmark
    scorer: Callable[[RunConfig], BaseScorer] = build_scorer
    reporter: Callable[[RunConfig, DistributedContext], ProgressReporter] = build_reporter


def prepare_benchmark(run: RunConfig, factories: Factories, distributed: DistributedContext) -> BaseImageBenchmark:
    """Build the run's benchmark; the main process downloads its dataset while the other workers wait."""
    benchmark = factories.benchmark(run)
    if distributed.enabled:
        if distributed.is_main_process:
            benchmark.ensure_dataset()
        distributed.barrier()
    else:
        benchmark.ensure_dataset()
    return benchmark


def cleanup_cuda_memory(stage: str, emit_log: bool = True) -> None:
    """Best-effort CUDA memory cleanup between major pipeline stages."""
    gc.collect()
    try:
        import torch
    except Exception:
        return
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
    except RuntimeError as exc:
        # Post-OOM the device may already be poisoned; record the cause so it isn't lost.
        logger.debug("torch.cuda.synchronize() during cleanup failed: %s", exc)
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        if emit_log:
            logger.info(
                "CUDA cleanup after %s: free=%.2f GiB total=%.2f GiB",
                stage,
                free_bytes / (1024**3),
                total_bytes / (1024**3),
            )
    except RuntimeError as exc:
        logger.debug("torch.cuda.mem_get_info() during cleanup failed: %s", exc)


class Shared(Generic[T]):
    """One model or scorer for all the runs of a phase: built on first use, closed when the ``with`` block ends."""

    def __init__(self, build: Callable[[RunConfig], T], what: str) -> None:
        self._build = build
        self._what = what
        self._value: T | None = None

    @property
    def started(self) -> bool:
        return self._value is not None

    def get(self, run: RunConfig) -> T:
        if self._value is None:
            try:
                self._value = self._build(run)
            except Exception as exc:
                raise RuntimeError(f"Failed to start the {self._what} for {run.model_name}: {exc}") from exc
        return self._value

    def __enter__(self) -> Shared[T]:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._value is None:
            return
        close = getattr(self._value, "close", None)
        self._value = None
        if callable(close):
            try:
                close()
            except Exception as close_exc:
                logger.error("Failed to close the %s cleanly: %s", self._what, close_exc)
        cleanup_cuda_memory(self._what, emit_log=False)
