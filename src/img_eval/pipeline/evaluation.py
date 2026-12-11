"""Evaluation phase: score each benchmark's generated images with one judge or reward model, started once."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from img_eval.benchmarks.base import BaseImageBenchmark, PreparedBenchmarkEvaluation, coverage_note
from img_eval.benchmarks.manager import get_benchmark_spec
from img_eval.cli_paths import evaluation_dir, generation_dir, generation_manifest_file, log_file, refusals_file
from img_eval.config import RunConfig
from img_eval.evaluators.mllm.base import BaseScorer, ScoringRequest, ScoringResponse
from img_eval.pipeline.runtime import Factories, Shared, check_run_bundle_model, prepare_benchmark
from img_eval.utils.distributed import (
    all_gather_objects,
    all_reduce_max_int,
    all_reduce_sum_int,
    configure_cuda_device,
    shard_batches,
    single_process_context,
)
from img_eval.utils.errors import rank_context
from img_eval.utils.logging import JUDGE_RESPONSE_LOG_ENV, run_log
from img_eval.utils.run_manifest import (
    discard_previous_evaluation,
    generation_manifest_matches,
    load_generation_manifest,
    write_run_manifest,
)

if TYPE_CHECKING:
    from img_eval.utils.distributed import DistributedContext
    from img_eval.utils.progress import ProgressReporter

logger = logging.getLogger(__name__)

# With a reward model on several GPUs, the ranks add up their progress every this many batches.
_PROGRESS_SYNC_INTERVAL_BATCHES = 4


def _collect_distributed_reward_responses(
    requests: list[ScoringRequest],
    local_responses: list[ScoringResponse],
    distributed: DistributedContext,
) -> list[ScoringResponse]:
    gathered = all_gather_objects(local_responses, distributed)
    if not distributed.is_main_process:
        return []

    responses_by_id: dict[str, ScoringResponse] = {}
    duplicate_ids: list[str] = []
    for rank_payload in gathered:
        for response in rank_payload:
            if response.request_id in responses_by_id:
                duplicate_ids.append(response.request_id)
                continue
            responses_by_id[response.request_id] = response

    if duplicate_ids:
        raise RuntimeError(
            f"Distributed reward evaluation produced duplicate response ids: {sorted(set(duplicate_ids))[:5]}"
        )

    ordered: list[ScoringResponse] = []
    missing_ids: list[str] = []
    for request in requests:
        response = responses_by_id.get(request.request_id)
        if response is None:
            missing_ids.append(request.request_id)
            continue
        ordered.append(response)

    if missing_ids:
        raise RuntimeError(
            f"Distributed reward evaluation produced incomplete responses. Missing request ids: {missing_ids[:5]}"
        )

    return ordered


@contextmanager
def _judge_response_log_env(output_dir: str, enabled: bool = False, overwrite: bool = True) -> Iterator[None]:
    if not enabled:
        yield
        return

    previous = os.getenv(JUDGE_RESPONSE_LOG_ENV)
    log_path = Path(output_dir) / "judge_responses.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        # Truncate stale results before each evaluation.
        log_path.write_text("", encoding="utf-8")
    os.environ[JUDGE_RESPONSE_LOG_ENV] = str(log_path)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(JUDGE_RESPONSE_LOG_ENV, None)
        else:
            os.environ[JUDGE_RESPONSE_LOG_ENV] = previous


def _parse_retry_loop(
    cfg: RunConfig,
    benchmark: BaseImageBenchmark,
    prepared: PreparedBenchmarkEvaluation,
    responses: list[ScoringResponse],
    scorer: BaseScorer,
) -> list[ScoringResponse]:
    """Send judge requests again for docs whose replies process_results could not use, returning updated responses."""
    profile_rounds = cfg.mllm_as_judge.parse_retry_max_rounds if cfg.mllm_as_judge is not None else 0
    max_rounds = (
        get_benchmark_spec(cfg.benchmark).judge_parse_retry_max_rounds if profile_rounds is None else profile_rounds
    )
    if max_rounds <= 0:
        return responses

    identify_fn = getattr(benchmark, "identify_retryable_requests", None)
    if identify_fn is None:
        return responses

    for retry_round in range(max_rounds):
        retryable_ids = identify_fn(prepared=prepared, responses=responses)
        if not retryable_ids:
            break
        retryable_set = set(retryable_ids)
        retry_requests = [r for r in prepared.request_bundle.requests if r.request_id in retryable_set]
        logger.info(
            "[EVALUATION] Parse-retry round %d/%d: retrying %d/%d requests",
            retry_round + 1, max_rounds, len(retry_requests), len(responses),
        )
        retry_responses = scorer.generate_batch(retry_requests, progress=None)
        retry_map = {r.request_id: r for r in retry_responses}
        responses = [
            replace(retry_map[resp.request_id], attempts=resp.attempts + 1) if resp.request_id in retry_map else resp
            for resp in responses
        ]
    return responses


def _shards_reward_requests(cfg: RunConfig, distributed: DistributedContext) -> bool:
    """Accelerate reward models split the requests across ranks; judges and API backends score in one process."""
    return (
        cfg.evaluator == "reward_model"
        and cfg.reward_model is not None
        and cfg.reward_model.inference_backend == "accelerate"
        and distributed.enabled
        and distributed.world_size > 1
    )


def _score_sharded(
    cfg: RunConfig,
    prepared: PreparedBenchmarkEvaluation,
    scorer: BaseScorer,
    distributed: DistributedContext,
    reporter: ProgressReporter,
) -> list[ScoringResponse]:
    """Score this rank's share of the requests; the main process gets every response back, in request order."""
    assert cfg.reward_model is not None
    requests = prepared.request_bundle.requests
    # Reward models that compare images of one prompt (DreamSim) must see whole groups.
    groups = getattr(scorer, "groups_by_prompt", False)
    group_key = scorer.request_group_key if groups else None  # type: ignore[attr-defined]
    local_batches = shard_batches(requests, distributed, cfg.reward_model.batch_size, group_key=group_key)
    logger.info(
        "[EVALUATION] Reward distributed shard rank=%d/%d local_requests=%d total_requests=%d",
        distributed.rank,
        distributed.world_size,
        sum(len(batch) for batch in local_batches),
        len(requests),
    )
    max_batch_count = all_reduce_max_int(len(local_batches), distributed)
    if requests and distributed.is_main_process:
        progress_cm: Any = reporter.stage("evaluation", total=len(requests), unit="request")
    else:
        progress_cm = nullcontext(None)

    local_responses: list[ScoringResponse] = []
    with progress_cm as progress:
        done_since_sync = 0
        # Every rank runs the same number of rounds, so the progress all-reduce below never waits forever.
        for batch_index in range(max_batch_count):
            request_batch = local_batches[batch_index] if batch_index < len(local_batches) else []
            if request_batch:
                batch_responses = scorer.generate_batch(request_batch, progress=None)
                if len(batch_responses) != len(request_batch):
                    raise RuntimeError(
                        f"Reward evaluator returned {len(batch_responses)} responses for {len(request_batch)} requests"
                    )
                local_responses.extend(batch_responses)
                done_since_sync += len(batch_responses)
            if (batch_index + 1) % _PROGRESS_SYNC_INTERVAL_BATCHES == 0 or batch_index + 1 == max_batch_count:
                global_done = all_reduce_sum_int(done_since_sync, distributed)
                done_since_sync = 0
                if progress is not None and global_done > 0:
                    progress.update(global_done)

    return _collect_distributed_reward_responses(
        requests=requests,
        local_responses=local_responses,
        distributed=distributed,
    )


def _score(
    cfg: RunConfig,
    benchmark: BaseImageBenchmark,
    prepared: PreparedBenchmarkEvaluation,
    scorer: BaseScorer,
    reporter: ProgressReporter,
) -> list[ScoringResponse]:
    requests = prepared.request_bundle.requests
    judge = cfg.evaluator == "mllm_as_judge"
    if judge:
        logger.info("[EVALUATION] Judge ready; scoring %d requests", len(requests))
    elif cfg.reward_model is not None:
        logger.info(
            "[EVALUATION] Reward model ready; scoring %d requests (inference_backend=%s)",
            len(requests),
            cfg.reward_model.inference_backend,
        )
    with reporter.stage("evaluation", total=len(requests), unit="request") as progress:
        if not judge:
            progress.message(f"Scoring requests (total={len(requests)})")
        responses = scorer.generate_batch(requests, progress=progress)
    if len(responses) != len(requests):
        raise RuntimeError(f"Scorer returned {len(responses)} responses for {len(requests)} requests")
    if judge:
        _check_judge_failures(responses)
        responses = _parse_retry_loop(
            cfg=cfg, benchmark=benchmark, prepared=prepared, responses=responses, scorer=scorer
        )
        _check_judge_failures(responses)  # a judge that went away during the re-asks
    return responses


def _check_judge_failures(responses: list[ScoringResponse]) -> None:
    """Fail when all judge requests fail; otherwise omit failed replies from scores.

    This distinguishes an unreachable or misconfigured endpoint from a low-scoring model.
    """
    failed = [response for response in responses if response.error is not None]
    if failed and len(failed) == len(responses):
        raise RuntimeError(f"All {len(responses)} judge requests failed; first error: {failed[0].error}")


def _generation_manifest(cfg: RunConfig) -> dict[str, Any] | None:
    """What ``gen/`` records about how its images were made (None: nothing), for the run manifest.

    The generation phase leaves a complete manifest of this run's settings behind before any evaluation starts.
    Any other manifest means that the images about to be scored are not, or not all, this run's: stop.
    """
    manifest = load_generation_manifest(cfg)
    if manifest is None:
        return None
    if not generation_manifest_matches(manifest, cfg) or manifest.get("complete") is not True:
        raise RuntimeError(
            f"{generation_manifest_file(cfg)} does not describe a finished generation with this run's settings: "
            "an interrupted generation, or another launch config, left images made with other settings in this "
            "run directory. Run the launch config again: its generation phase replaces them before it evaluates."
        )
    return manifest


class _UnstartedScorer(BaseScorer):
    """Stands in for the scorer while a benchmark builds its requests, so that the scorer can start after them.

    Which requests a benchmark builds depends on the scorer's kind alone (a reward model scores each image with its
    prompt; a judge gets what ``process_request`` builds), and the launch file names the kind. A judge server or a
    reward model takes minutes to start, so it is started only for a benchmark that has a request to send.
    """

    def __init__(self, cfg: RunConfig) -> None:
        self.is_reward_scorer = cfg.evaluator == "reward_model"

    def generate_batch(self, requests: list[ScoringRequest], progress: Any = None) -> list[ScoringResponse]:
        raise RuntimeError("The scorer was not started: no request was expected")


def _start_scorer(cfg: RunConfig, scorer: Shared[BaseScorer]) -> BaseScorer:
    if cfg.evaluator == "mllm_as_judge":
        logger.info("[EVALUATION] Initializing judge")
    elif cfg.reward_model is not None:
        logger.info(
            "[EVALUATION] Initializing reward runtime backend=%s inference_backend=%s",
            cfg.reward_model.backend,
            cfg.reward_model.inference_backend,
        )
    return scorer.get(cfg)


def _evaluate_run(
    cfg: RunConfig,
    scorer: Shared[BaseScorer],
    distributed: DistributedContext,
    factories: Factories,
) -> dict[str, Any]:
    if distributed.is_main_process:
        logger.info("[EVALUATION] START model=%s benchmark=%s", cfg.model_name, cfg.benchmark)
        logger.info("[EVALUATION] Preparing dataset cache=%s", cfg.dataset_dir or "huggingface-default")
    output_dir = evaluation_dir(cfg)
    try:
        check_run_bundle_model(cfg, record=False)
        # From here on the directory shows this evaluation's results or none: one that fails or is interrupted must
        # not leave an earlier one's summary behind.
        if distributed.is_main_process and discard_previous_evaluation(cfg):
            logger.info("[EVALUATION] Removed the results of the previous evaluation in %s", output_dir)
        generation = _generation_manifest(cfg)
        benchmark = prepare_benchmark(cfg, factories, distributed)
        logger.info("[EVALUATION] Starting benchmark evaluation")
        if cfg.log_judge_responses:
            logger.info("[EVALUATION] Logging judge responses to %s", output_dir / "judge_responses.jsonl")
        log_responses = _judge_response_log_env(
            str(output_dir), enabled=cfg.log_judge_responses, overwrite=cfg.overwrite_responses
        )
        with log_responses:
            image_dir = str(generation_dir(cfg))
            # The requests first: the scorer starts only if there is one to send.
            scorer_runtime: BaseScorer = scorer.get(cfg) if scorer.started else _UnstartedScorer(cfg)
            prepared = benchmark.prepare_evaluation(image_dir=image_dir, scorer=scorer_runtime)
            if prepared.request_bundle.requests and not scorer.started:
                unstarted, scorer_runtime = scorer_runtime, _start_scorer(cfg, scorer)
                if getattr(scorer_runtime, "is_reward_scorer", False) != unstarted.is_reward_scorer:
                    # A scorer factory that builds the other kind than the launch file names gets its own requests.
                    prepared = benchmark.prepare_evaluation(image_dir=image_dir, scorer=scorer_runtime)
            responses: list[ScoringResponse] = []
            if not prepared.request_bundle.requests:
                what = "judge" if cfg.evaluator == "mllm_as_judge" else "reward model"
                logger.info(
                    "[EVALUATION] No scoring requests%s", "" if scorer.started else f": the {what} is not started"
                )
            else:
                reporter = factories.reporter(cfg, distributed)
                if _shards_reward_requests(cfg, distributed):
                    responses = _score_sharded(cfg, prepared, scorer_runtime, distributed, reporter)
                else:
                    responses = _score(cfg, benchmark, prepared, scorer_runtime, reporter)
            summary: dict[str, Any] = {}
            if distributed.is_main_process:
                summary = benchmark.evaluate_prepared_with_responses(
                    prepared=prepared,
                    output_dir=str(output_dir),
                    scorer=scorer_runtime,
                    responses=responses,
                )
    except Exception as exc:
        raise RuntimeError(
            f"Evaluation failed for {cfg.model_name} on {cfg.benchmark} [{rank_context()}]: {exc}"
        ) from exc

    if distributed.enabled:
        distributed.barrier()
    if not distributed.is_main_process:
        return {}
    if generation is None:
        logger.warning(
            "[EVALUATION] %s has no generation manifest (the generation phase, which writes it, did not run here): "
            "run_manifest.json lists the launch file's generation settings, which nothing ties to the images that "
            "were scored",
            generation_dir(cfg),
        )
    elif generation.get("unrecorded_images"):
        logger.warning(
            "[EVALUATION] %s of the images in %s do not record the settings they were generated with (images made "
            "with another tool, for example), so nothing shows that they match the generation settings in "
            "run_manifest.json; it counts them as generation.unrecorded_images",
            generation["unrecorded_images"],
            generation_dir(cfg),
        )
    write_run_manifest(
        cfg=cfg,
        output_dir=output_dir,
        generation=generation,
        num_processes=distributed.world_size if _shards_reward_requests(cfg, distributed) else 1,
    )
    _warn_missing_images(cfg, summary, generation)
    _warn_unusable_replies(cfg, summary)
    logger.info("[EVALUATION] DONE evaluated=%s%s", summary.get("num_evaluated", "?"), coverage_note(summary))
    return summary


def _warn_missing_images(cfg: RunConfig, summary: dict[str, Any], generation: dict[str, Any] | None) -> None:
    """Warn when images of the plan do not exist: their documents are not scored, so the scores cover fewer prompts
    than the benchmark has."""
    missing = summary.get("num_missing_images")
    if not isinstance(missing, int) or not missing:
        return
    refused = generation.get("refused_images") if generation is not None else None
    logger.warning(
        "[EVALUATION] %s: %d images are missing%s. A document with a missing image is left out, so the scores rest "
        "on the other documents (summary: num_missing_images).",
        cfg.benchmark,
        missing,
        f"; the model's provider refused {refused} ({refusals_file(cfg)})" if refused else "",
    )


def _warn_unusable_replies(cfg: RunConfig, summary: dict[str, Any]) -> None:
    """Warn when many judge replies cannot be scored.

    Official rubrics may omit them or count them as wrong; the remaining score may hide poor coverage.
    """
    asked = summary.get("num_judge_requests")
    counts = {key: summary.get(key) for key in ("num_judge_parse_failed", "num_judge_requests_failed")}
    failed = sum(value for value in counts.values() if isinstance(value, int))
    if cfg.evaluator != "mllm_as_judge" or not isinstance(asked, int) or not asked or failed * 10 < asked:
        return
    logger.warning(
        "[EVALUATION] %s: %d of %d judge replies could not be used (summary: %s); its scores rest on the others, or "
        "count these as wrong where its official rules do. Check the replies (log_judge_responses: true): a judge "
        "that thinks before it answers needs max_tokens for its reasoning (%s here) or its thinking turned off.",
        cfg.benchmark,
        failed,
        asked,
        ", ".join(key for key, value in counts.items() if isinstance(value, int) and value),
        "no limit" if cfg.benchmark_args.get("max_tokens") == -1 else cfg.benchmark_args.get("max_tokens", "unset"),
    )


def run_evaluation(
    runs: Sequence[RunConfig],
    distributed: DistributedContext | None = None,
    factories: Factories | None = None,
    on_error: Callable[[RunConfig, BaseException], None] | None = None,
    on_done: Callable[[RunConfig], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Score each run's (benchmark's) generated images with one judge or reward model, started when first needed.

    Returns each benchmark's summary on the main process. The first failure is raised, unless ``on_error`` is given:
    then a failed benchmark is passed to it and the next one runs (single process only). ``on_done`` is called on
    the main process once a benchmark's results, summary and run manifest are written.
    """
    context = distributed or single_process_context()
    factories = factories or Factories()
    configure_cuda_device(context)
    summaries: dict[str, dict[str, Any]] = {}
    with Shared(factories.scorer, "evaluator") as scorer:
        for cfg in runs:
            with run_log(log_file(cfg)):
                try:
                    summary = _evaluate_run(cfg, scorer, context, factories)
                except Exception as exc:
                    if on_error is None:
                        raise
                    on_error(cfg, exc)
                    continue
            if context.is_main_process:
                summaries[cfg.benchmark] = summary
                if on_done is not None:
                    on_done(cfg)
    return summaries
