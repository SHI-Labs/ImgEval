"""Run generation and evaluation for each benchmark in ``img_eval <launch.yaml>``.

Phases share a model or scorer across benchmarks and run locally or in Accelerate workers.
Workers receive their phase through environment variables.
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from img_eval.cli_paths import evaluation_dir, generation_dir, log_file, run_bundle_dir, summary_file
from img_eval.config import LaunchConfig, PipelineRunFileConfig, RunConfig, load_launch_config
from img_eval.pipeline.evaluation import run_evaluation
from img_eval.pipeline.generation import (
    log_generation_outcome,
    log_reused_images,
    prepare_generation_precheck,
    run_generation,
)
from img_eval.pipeline.runtime import build_benchmark
from img_eval.utils.distributed import (
    destroy_distributed_process_group,
    get_distributed_context,
    visible_cuda_device_count,
)
from img_eval.utils.errors import report_failure
from img_eval.utils.logging import (
    append_to_run_log,
    install_stderr_noise_filter,
    log_key_values,
    run_log,
    setup_logging,
)
from img_eval.utils.run_manifest import complete_generation
from img_eval.version import __version__

logger = logging.getLogger(__name__)

GENERATION = "generation"
EVALUATION = "evaluation"
# Set by the parent process for the Accelerate workers of one step.
_PHASE_ENV = "IMG_EVAL_INTERNAL_PHASE"
_BENCHMARKS_ENV = "IMG_EVAL_INTERNAL_BENCHMARK"
_LOG_LEVEL_ENV = "IMG_EVAL_INTERNAL_LOG_LEVEL"
# Directory where the main worker leaves a file named after each benchmark the step finished.
_DONE_DIR_ENV = "IMG_EVAL_INTERNAL_DONE_DIR"
# How long an interrupted run waits for the Accelerate launcher to stop its workers before killing it. Longer than
# the 30 s the launcher itself gives a worker that does not react to SIGTERM (one inside a torch.distributed call)
# before it kills that worker: killed any earlier, the launcher would leave such a worker behind.
_LAUNCHER_STOP_TIMEOUT_S = 45.0
# The run logs of the benchmarks that the run of a launch file has not finished, by benchmark. _run_launch keeps it;
# main() reads it when the run is stopped, to say so in each of them.
_unfinished_run_logs: dict[str, Path] = {}


@dataclass(frozen=True)
class Step:
    """One phase for some benchmarks, run in this process or in ``num_gpu`` Accelerate workers."""

    phase: str
    runs: tuple[RunConfig, ...]
    accelerate: bool


def _reward_on_accelerate(run: RunConfig) -> bool:
    return (
        run.evaluator == "reward_model"
        and run.reward_model is not None
        and run.reward_model.inference_backend == "accelerate"
    )


def plan_steps(launch: LaunchConfig, pending_images: Mapping[str, int]) -> list[Step]:
    """What the parent process runs, in order.

    ``pending_images`` (benchmark -> images still to generate) is only consulted with ``num_gpu > 1``, where launching
    Accelerate workers is skipped for benchmarks whose images all exist; a single process checks that itself.
    """
    steps: list[Step] = []
    if launch.num_gpu > 1:
        pending = tuple(run for run in launch.runs if pending_images.get(run.benchmark, 0) > 0)
        if pending:
            steps.append(Step(GENERATION, pending, accelerate=True))
    else:
        steps.append(Step(GENERATION, launch.runs, accelerate=False))
    if not launch.skip_evaluation:
        accelerate = launch.num_gpu > 1 and _reward_on_accelerate(launch.runs[0])
        steps.append(Step(EVALUATION, launch.runs, accelerate=accelerate))
    return steps


def _pending_images(run: RunConfig) -> int:
    benchmark = build_benchmark(run)
    benchmark.ensure_dataset()
    precheck = prepare_generation_precheck(run, benchmark)
    logger.info(
        "[GENERATION] Precheck: total_prompts=%d total_images=%d pending=%d",
        precheck.total_prompts,
        precheck.total_images,
        precheck.pending_images,
    )
    log_reused_images(precheck)
    if precheck.pending_images == 0:
        logger.info(
            "[GENERATION] %s; skipping Accelerate launch",
            "No image is left to request" if precheck.kept_refusals else "All images already exist",
        )
        # No worker will run this benchmark's generation: none of its images has to be generated. This process
        # closes it, as the main worker would: the manifest, the refusals that were kept, the number of images.
        complete_generation(run, generated=False, unrecorded_images=precheck.num_unrecorded_images)
        log_generation_outcome(run, precheck)
    return precheck.pending_images


def _relaunch(
    phase: str, runs: tuple[RunConfig, ...], launch: LaunchConfig, log_level: str, done_dir: Path
) -> None:
    """Run ``phase`` for ``runs`` in ``num_gpu`` Accelerate workers (this CLI again) and wait for them."""
    reward = runs[0].reward_model
    mixed_precision = reward.accelerate_mixed_precision if phase == EVALUATION and reward is not None else "no"
    # Invoke Accelerate with this interpreter so scheduled jobs use the same environment as img_eval.
    command = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--num_processes",
        str(launch.num_gpu),
        "--num_machines",
        "1",
        # Accelerate's fixed default (29500) makes two launches on one machine collide.
        "--main_process_port",
        str(_free_port()),
        "--mixed_precision",
        mixed_precision,
        "--dynamo_backend",
        "no",
        "--multi_gpu",
        "-m",
        "img_eval.cli",
        str(launch.path),
    ]
    log_key_values(
        logger,
        f"Launching distributed {phase} with Accelerate",
        [
            ("num_processes", launch.num_gpu),
            ("model", runs[0].model_name),
            ("benchmarks", ", ".join(run.benchmark for run in runs)),
        ],
    )
    logger.debug("ACCELERATE_COMMAND=%s", " ".join(command))
    env = os.environ.copy()
    env.setdefault("PYTHONWARNINGS", "ignore::DeprecationWarning")
    env.update(
        {
            _PHASE_ENV: phase,
            _BENCHMARKS_ENV: ",".join(run.benchmark for run in runs),
            _LOG_LEVEL_ENV: log_level,
            _DONE_DIR_ENV: str(done_dir),
        }
    )
    returncode = _run_launcher(command, env, launch.working_dir)
    if returncode != 0:
        logs = ", ".join(str(log_file(run)) for run in runs)
        raise RuntimeError(f"Accelerate {phase} failed with exit code {returncode}. Worker logs: {logs}")


def _free_port() -> int:
    """A TCP port that is free now, for the workers of one Accelerate launch to meet on.

    Accelerate picks one itself when given port 0, but only from 1.7.0 on: earlier releases hand the 0 on to the
    workers, which then never find each other.
    """
    with socket.socket() as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _run_launcher(command: list[str], env: dict[str, str], cwd: Path) -> int:
    """Run the Accelerate launcher and return its exit code; if this process is interrupted, stop the launcher first.

    SIGTERM (SystemExit from the handler) and Ctrl-C arrive while this process waits. The launcher then gets SIGTERM
    and time to stop its workers. ``subprocess.run`` would kill it at once, and the workers would keep their GPUs.
    """
    proc = subprocess.Popen(command, env=env, cwd=cwd)
    try:
        return proc.wait()
    except BaseException:
        proc.terminate()
        try:
            proc.wait(timeout=_LAUNCHER_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise


def _describe_evaluator(launch: LaunchConfig, run: RunConfig) -> str:
    if launch.skip_evaluation:
        return "none (skip_evaluation=true)"
    judge = run.mllm_as_judge
    if judge is not None:
        if judge.backend != "remote":
            return "mllm_as_judge local vLLM (configured via mllm_as_judge.vllm.serve_config)"
        apis = judge.remote_api_configs()
        concurrency = sum(max(1, int(api.batch_size)) for api in apis)
        if len(apis) == 1:
            return f"mllm_as_judge remote API (model={apis[0].model}, concurrency={concurrency})"
        return f"mllm_as_judge remote API pool (endpoints={len(apis)}, total_concurrency={concurrency})"
    reward = run.reward_model
    if reward is None:
        return "unavailable"
    if reward.inference_backend == "openai" and reward.openai is not None:
        where = "remote API" if reward.openai.backend == "remote" else "local vLLM"
        return f"reward_model backend={reward.backend} via OpenAI {where} (model={reward.openai.api.model})"
    if reward.inference_backend == "accelerate" and launch.num_gpu > 1:
        return (
            f"reward_model backend={reward.backend} (Accelerate num_gpu={launch.num_gpu}, "
            f"mixed_precision={reward.accelerate_mixed_precision})"
        )
    return f"reward_model backend={reward.backend} (single-process, inference_backend={reward.inference_backend})"


def _log_run_plan(launch: LaunchConfig, run: RunConfig) -> None:
    gpus = (
        f"num_gpu={launch.num_gpu}: generation uses Accelerate multi-process."
        if launch.num_gpu > 1
        else "num_gpu=1: generation runs in a single process."
    )
    dataset_limit = "full dataset" if run.dataset_limit < 0 else f"first {run.dataset_limit} items (dataset order)"
    layout = "gen/, run.log" if launch.skip_evaluation else f"gen/, {evaluation_dir(run).name}/, run.log"
    log_key_values(
        logger,
        "Run plan",
        [
            ("model", run.model_name),
            ("model_path", run.model_path),
            ("benchmark", run.benchmark),
            ("gpus", gpus),
            ("evaluator", _describe_evaluator(launch, run)),
            ("batch_size (per process)", run.batch_size),
            ("skip_evaluation", launch.skip_evaluation),
            ("overwrite_existing", run.overwrite_existing),
            ("images_per_prompt", run.images_per_prompt),
            ("eval_random_sample", run.eval_random_sample),
            ("dataset_limit", dataset_limit),
            ("run_dir", run_bundle_dir(run)),
            ("run_layout", layout),
            ("log_file", log_file(run)),
        ],
    )


def _log_result_locations(launch: LaunchConfig, run: RunConfig) -> None:
    rows: list[tuple[str, object]] = [("run_dir", run_bundle_dir(run)), ("generation_dir", generation_dir(run))]
    if not launch.skip_evaluation:
        rows += [("evaluation_dir", evaluation_dir(run)), ("summary_file", summary_file(run))]
    rows.append(("log_file", log_file(run)))
    log_key_values(logger, "Run outputs", rows)


def _run_launch(launch: LaunchConfig, log_level: str) -> dict[str, str]:
    """Run every step of the plan; returns the benchmarks that failed, with why (the others still run)."""
    failures: dict[str, str] = {}
    _unfinished_run_logs.clear()
    _unfinished_run_logs.update({run.benchmark: log_file(run) for run in launch.runs})

    def record(run: RunConfig, exc: BaseException) -> None:
        with run_log(log_file(run)):
            report_failure(logger, f"Benchmark {run.benchmark} failed", exc)
        # Not the exception: its traceback would keep the model and the failed batch in memory for the rest of the run.
        failures[run.benchmark] = f"{type(exc).__name__}: {exc}"
        _unfinished_run_logs.pop(run.benchmark, None)  # finished: its log ends with the failure

    pending: dict[str, int] = {}
    for run in launch.runs:
        with run_log(log_file(run)):
            _log_run_plan(launch, run)
            if launch.num_gpu > 1:
                try:
                    pending[run.benchmark] = _pending_images(run)
                except Exception as exc:
                    record(run, exc)

    steps = plan_steps(launch, pending)
    # The steps each benchmark has before it. One with none is finished: its images exist and it is not evaluated.
    steps_left = Counter(run.benchmark for step in steps for run in step.runs)
    for run in launch.runs:
        if not steps_left[run.benchmark]:
            _unfinished_run_logs.pop(run.benchmark, None)

    def done(run: RunConfig) -> None:
        """A step ran ``run`` to its end: the benchmark is finished when that was its last."""
        steps_left[run.benchmark] -= 1
        if not steps_left[run.benchmark]:
            _unfinished_run_logs.pop(run.benchmark, None)

    for step in steps:
        runs = tuple(run for run in step.runs if run.benchmark not in failures)
        if not runs:
            continue
        if step.accelerate:
            with tempfile.TemporaryDirectory(prefix="img_eval_done_") as done_dir:
                try:
                    _relaunch(step.phase, runs, launch, log_level, Path(done_dir))
                except Exception as exc:
                    # Workers stop at the first failing benchmark; those they finished before it are not failures.
                    for run in runs:
                        if not (Path(done_dir) / run.benchmark).is_file():
                            record(run, exc)
                finally:
                    # Also when the run is being stopped: what the workers finished before that is finished.
                    for run in runs:
                        if (Path(done_dir) / run.benchmark).is_file():
                            done(run)
        elif step.phase == GENERATION:
            run_generation(runs, on_error=record, on_done=done)
        else:
            run_evaluation(runs, on_error=record, on_done=done)

    for run in launch.runs:
        if run.benchmark not in failures:
            with run_log(log_file(run)):
                _log_result_locations(launch, run)
    _unfinished_run_logs.clear()
    return failures


def _note_in_unfinished_run_logs(line: str) -> None:
    """Write the line that says how the run was stopped into the run log of every benchmark it had not finished.

    A benchmark is finished when the last step planned for it has ended (its evaluation; its generation when nothing
    is evaluated) or when it failed. The others get the line, also those whose turn had not come: without it their
    log ends in the middle of the run, or with the plan, and does not say why there are no results.
    """
    for path in _unfinished_run_logs.values():
        # The console has the line. A log that cannot be written must not change how the run ends.
        with contextlib.suppress(OSError):
            append_to_run_log(path, logging.ERROR, logger.name, line)
    _unfinished_run_logs.clear()


def _run_worker(launch: LaunchConfig, phase: str, benchmarks: str) -> None:
    """An Accelerate worker: run ``phase`` for the given benchmarks; the first failure stops every worker."""
    names = [name.strip() for name in benchmarks.split(",") if name.strip()]
    runs = [launch.run(name) for name in names] if names else list(launch.runs)
    distributed = get_distributed_context()
    done_dir = os.getenv(_DONE_DIR_ENV)

    def done(run: RunConfig) -> None:
        if done_dir:
            (Path(done_dir) / run.benchmark).touch()

    try:
        if phase == GENERATION:
            run_generation(runs, distributed, on_done=done)
        elif phase == EVALUATION:
            run_evaluation(runs, distributed, on_done=done)
        else:
            raise ValueError(f"Invalid {_PHASE_ENV}={phase!r}; expected {GENERATION!r} or {EVALUATION!r}")
    finally:
        destroy_distributed_process_group(distributed)


def _validate_num_gpu(num_gpu: int, parser: argparse.ArgumentParser) -> None:
    if num_gpu <= 1:
        return
    visible_count = visible_cuda_device_count()
    if visible_count <= 0:
        parser.error("num_gpu > 1 requires CUDA GPUs, but no visible CUDA devices were found")
    if num_gpu > visible_count:
        parser.error(f"Requested num_gpu={num_gpu}, but only {visible_count} CUDA device(s) are visible")


def build_parser() -> argparse.ArgumentParser:
    """Build parser for the public CLI command format.

    Primary usage:
        img_eval <config.yaml>
    """
    parser = argparse.ArgumentParser(
        description="Run text-to-image generation and benchmark evaluation end-to-end.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  img_eval configs/models/sana.yaml    # quickstart (open weights, single GPU)\n"
            "  img_eval configs/models/pixart.yaml  # any built-in config under configs/models/\n"
            "  img_eval check-benchmark path/to/my_benchmark  # check a benchmark's hooks on CPU in seconds"
        ),
    )
    parser.add_argument("config", help="One-file launch config path (e.g. configs/models/sana.yaml).")
    parser.add_argument("--version", action="version", version=f"img_eval {__version__}")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    try:
        if os.environ.get("TORCHELASTIC_ERROR_FILE"):
            # Multi-GPU Accelerate worker: record failures in the torchelastic agent's error file. Imported lazily
            # so torch stays off the start-up path of processes that never need it (config errors, judge-only runs).
            from torch.distributed.elastic.multiprocessing.errors import record

            record(_main)(argv)
            return
        faulthandler.enable(all_threads=True)
        _main(argv)
    except KeyboardInterrupt:
        # Ctrl-C ends with SIGINT's status, 130. Python would see to that itself, but not once torch's compiler
        # module is loaded (diffusers pipelines and most reward backends load it through torchvision): its exit
        # hook makes the interpreter forget the interrupt, and the process ended with status 1.
        logger.error("Interrupted")
        _note_in_unfinished_run_logs("Interrupted")
        raise SystemExit(128 + signal.SIGINT) from None
    except SystemExit as exc:
        # SIGTERM (_exit_on_sigterm). The Accelerate workers of a run are stopped with it too: the parent says it once.
        if exc.code == 128 + signal.SIGTERM and not os.getenv(_PHASE_ENV):
            logger.error("Terminated")
            _note_in_unfinished_run_logs("Terminated")
        raise


def _launch_file_error(exc: Exception) -> str:
    """A launch-file mistake as one line per problem: the key, what is wrong with it, and the value where it helps.

    pydantic's own report spreads each problem over four lines (a header, the key, the message with type tags, a
    link to its documentation).
    """
    if not isinstance(exc, ValidationError):
        return str(exc)
    # A problem in the launch file itself needs no further name; one in a judge or reward config names its schema.
    schema = "" if exc.title in (PipelineRunFileConfig.__name__, RunConfig.__name__) else f"{exc.title}: "
    lines = []
    for error in exc.errors(include_url=False, include_context=False):
        key = ".".join(str(part) for part in error["loc"])
        own = error["type"] == "value_error"  # raised by img_eval's validators, which name the key themselves
        message = error["msg"].removeprefix("Value error, ")
        value = error.get("input")
        if not own and error["type"] not in ("missing", "extra_forbidden") and isinstance(value, str | int | float):
            message += f" (got {value!r})"
        lines.append(f"{schema}{message}" if own or not key else f"{schema}{key}: {message}")
    return "\n".join(lines)


def _exit_on_sigterm(signum: int, _frame: object) -> None:
    # Raise SystemExit on SIGTERM so cleanup handlers stop a local judge server.
    raise SystemExit(128 + signum)


def _main(argv: list[str] | None) -> None:
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    install_stderr_noise_filter()
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["check-benchmark"]:
        from img_eval.check_benchmark import main as check_benchmark

        sys.exit(check_benchmark(argv[1:]))
    parser = build_parser()
    args = parser.parse_args(argv)
    # Report a missing launch file directly rather than surfacing a YAML traceback.
    if not Path(args.config).is_file():
        parser.error(f"Launch config not found: {args.config}")

    log_level = os.getenv(_LOG_LEVEL_ENV, "INFO").strip().upper() or "INFO"
    setup_logging(level=log_level)
    try:
        launch = load_launch_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(_launch_file_error(exc))

    phase = os.getenv(_PHASE_ENV, "").strip().lower()
    if phase:
        try:
            _run_worker(launch, phase, os.getenv(_BENCHMARKS_ENV, ""))
        except Exception as exc:
            report_failure(logger, f"{phase.capitalize()} worker failed", exc)
            raise SystemExit(1) from exc
        return

    _validate_num_gpu(launch.num_gpu, parser)
    failures = _run_launch(launch, log_level)
    total = len(launch.runs)
    if failures:
        logger.error("Failed benchmarks (%d/%d): %s", len(failures), total, ", ".join(failures))
        raise SystemExit(1)
    if launch.skip_evaluation:
        logger.info("Generation completed (skip_evaluation=true; evaluation skipped)")
    elif total > 1:
        logger.info("All %d benchmarks completed successfully", total)
    else:
        logger.info("Pipeline completed")


if __name__ == "__main__":
    main()
