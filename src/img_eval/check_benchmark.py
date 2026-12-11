"""Run ``img_eval check-benchmark`` to exercise benchmark hooks on CPU.

Dummy images (edits blend the source) and optional canned ``--reply`` test plans, judge requests,
parsing and aggregation for ``--limit`` docs; ``--reward`` uses dummy reward scoring.
No GPU, model weights or judge server are needed.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from img_eval.config import RunConfig
    from img_eval.evaluators.mllm.base import ScoringRequest, ScoringResponse
    from img_eval.utils.progress import ProgressSink

logger = logging.getLogger("img_eval.check_benchmark")

_DEFAULT_REPLY = "<think>checked</think> 3"
# The default reply to a request that asks for logprobs. Such a request is scored from the reply's tokens (GenEval2
# and LPD-Bench score the first one), so the reply, which is its only token here, has to be an answer.
_DEFAULT_TOKEN_REPLY = "Yes"
# The judge config of a check run: no server answers it, CannedJudge does, so the key is a placeholder too.
_CANNED_JUDGE_CONFIG = {
    "backend": "remote",
    "api_pool": [{"model": "canned", "base_url": "http://127.0.0.1:9/v1", "api_key": "EMPTY"}],
}


class CannedJudge:
    """Stands in for ``OpenAIJudge``: converts each request like the real client, then replies with fixed text.

    ``reply`` answers every request. Without one, a request gets the default reply for what it asks: text that
    starts with reasoning, or, when it asks for logprobs, an answer as the only token.
    """

    def __init__(self, reply: str | None = None) -> None:
        from img_eval.config import JudgeConfig
        from img_eval.evaluators.mllm.openai_judge import OpenAIJudge

        self._client = OpenAIJudge.__new__(OpenAIJudge)  # used only to convert payloads: no server, no connection
        self._client.cfg = JudgeConfig.model_validate(_CANNED_JUDGE_CONFIG)
        self.reply = reply
        self.requests: list[dict[str, Any]] = []
        self.replies: list[str] = []  # the distinct replies given, in order

    def generate_batch(
        self, requests: list[ScoringRequest], progress: ProgressSink | None = None
    ) -> list[ScoringResponse]:
        from img_eval.evaluators.mllm.base import ScoringResponse

        responses = []
        for request in requests:
            payload = self._client._normalize_chat_payload(dict(request.payload), default_model="canned")
            self.requests.append(payload)
            # A request that asks for logprobs (GenEval2, LPD-Bench) gets them, as from an OpenAI-compatible server:
            # the reply as its only token, with probability 1.
            wants_logprobs = bool(payload.get("logprobs"))
            reply = self.reply
            if reply is None:
                reply = _DEFAULT_TOKEN_REPLY if wants_logprobs else _DEFAULT_REPLY
            if reply not in self.replies:
                self.replies.append(reply)
            token = {"token": reply, "logprob": 0.0}
            logprobs = [{**token, "top_logprobs": [token]}] if wants_logprobs else None
            responses.append(ScoringResponse(request_id=request.request_id, text=reply, logprobs=logprobs))
            if progress is not None:
                progress.update()
        return responses

    def describe_replies(self) -> str:
        """The replies given, for the report: the default for requests that ask for logprobs says why it differs."""
        described = []
        for reply in self.replies:
            chosen = self.reply is None and reply == _DEFAULT_TOKEN_REPLY
            described.append(f"{reply!r}" + (", the answer a request for logprobs gets" if chosen else ""))
        return "; ".join(described) or "none"

    def close(self) -> None:
        pass


def _benchmark_name(target: str) -> tuple[str, Path | None]:
    """The benchmark's name; a directory holding ``benchmark.yaml`` is added to the benchmark search path."""
    path = Path(target).expanduser()
    if not path.is_dir():
        return target, None
    yaml_path = path / "benchmark.yaml"
    if not yaml_path.is_file():
        raise SystemExit(f"check-benchmark: {path} has no benchmark.yaml")
    from img_eval.benchmarks.manager import _load_yaml_simple

    name = str(_load_yaml_simple(yaml_path).get("benchmark"))
    roots = os.environ.get("IMG_EVAL_BENCHMARK_PATHS", "")
    os.environ["IMG_EVAL_BENCHMARK_PATHS"] = os.pathsep.join(filter(None, [str(path.resolve()), roots]))
    return name, yaml_path.resolve()


def _write_launch(tmp: Path, benchmark: str, output_dir: Path, args: argparse.Namespace) -> Path:
    if args.reward:
        (tmp / "reward.yaml").write_text("dummy:\n  inference_backend: accelerate\n", encoding="utf-8")
        evaluator = {"reward_model_config": {"backend": "dummy", "config_path": str(tmp / "reward.yaml")}}
    else:
        (tmp / "judge.yaml").write_text(yaml.safe_dump(_CANNED_JUDGE_CONFIG), encoding="utf-8")
        evaluator = {"mllm_as_judge_config": {"config_path": str(tmp / "judge.yaml")}}
    launch = {
        "generation": {"model_name": "dummy", "model_path": "none", "batch_size": 4, "images_per_prompt": 1},
        "general": {"num_gpu": 1, "output_dir": str(output_dir)},
        "evaluation": {"benchmark": benchmark, "dataset_limit": args.limit, "evaluator_config": evaluator},
    }
    if args.dataset_dir is not None:
        launch["general"]["dataset_dir"] = args.dataset_dir
    path = tmp / "launch.yaml"
    path.write_text(yaml.safe_dump(launch, sort_keys=False), encoding="utf-8")
    return path


def _report(run: RunConfig, judge: CannedJudge | None, keep: bool) -> int:
    from img_eval.cli_paths import evaluation_dir, generation_dir, summary_file

    summary = json.loads(summary_file(run).read_text(encoding="utf-8"))
    # Unlike full runs, check-benchmark treats every hook error as a failure.
    hook_errors = summary.get("num_process_results_failed", 0)
    status = f"FAILED: process_results raised on {hook_errors} docs (errors above)" if hook_errors else "OK"
    images = [path for path in generation_dir(run).iterdir() if path.is_file() and path.suffix != ".json"]
    lines = [f"check-benchmark {run.benchmark}: {status}", f"  generated images: {len(images)}"]
    if judge is not None:
        lines.append(f"  judge requests: {len(judge.requests)} (canned reply: {judge.describe_replies()})")
        if judge.requests:
            content = judge.requests[0]["messages"][-1]["content"]
            parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
            text = " | ".join(part["text"] for part in parts if part.get("type") == "text")
            pictures = sum(1 for part in parts if part.get("type") == "image_url")
            lines.append(f"  first request: {pictures} image(s); text: {text[:300]!r}")
    results = evaluation_dir(run) / "results.jsonl"
    if results.is_file():
        rows = results.read_text(encoding="utf-8").splitlines()
        lines.append(f"  results.jsonl: {len(rows)} rows; first: {rows[0][:300] if rows else '-'}")
    lines.append(f"  summary: {json.dumps(summary, default=str)[:600]}")
    if judge is not None and summary.get("num_judge_parse_failed"):
        lines.append(
            f"  note: {summary['num_judge_parse_failed']} judge replies did not parse; pass --reply with an answer "
            "in the format your process_results expects"
        )
    if keep:
        lines.append(f"  run bundle: {generation_dir(run).parent}")
    print("\n".join(lines))
    return 1 if hook_errors else 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="img_eval check-benchmark",
        description=(
            "Run a benchmark's hooks end to end on CPU in seconds: the first --limit docs are generated by the dummy "
            "model and scored by a canned judge reply (--reply) or, with --reward, the dummy reward model."
        ),
    )
    parser.add_argument("benchmark", help="a benchmark name, or the directory holding your benchmark.yaml")
    parser.add_argument("--limit", type=int, default=4, help="docs to run (default 4; -1 runs them all)")
    parser.add_argument(
        "--reply",
        help=f"canned judge reply (default {_DEFAULT_REPLY!r}; {_DEFAULT_TOKEN_REPLY!r} to a request that asks for "
        "logprobs, which is scored from the reply's tokens)",
    )
    parser.add_argument("--reward", action="store_true", help="score with the dummy reward model instead of a judge")
    parser.add_argument(
        "--dataset-dir",
        help="where datasets are cached (default: like a run without general.dataset_dir: $HF_DATASETS_CACHE, "
        "else $HF_HOME/datasets, else ~/.cache/huggingface/datasets)",
    )
    parser.add_argument("--output-dir", help="keep the run bundle here (default: a temporary directory)")
    parser.add_argument("--verbose", action="store_true", help="show the run's INFO logs")
    args = parser.parse_args(argv)

    from img_eval.benchmarks.manager import get_benchmark_spec
    from img_eval.config import load_launch_config
    from img_eval.evaluators.mllm.evaluator import MLLMJudgeEvaluator
    from img_eval.pipeline.evaluation import run_evaluation
    from img_eval.pipeline.generation import run_generation
    from img_eval.pipeline.runtime import Factories
    from img_eval.utils.errors import report_failure
    from img_eval.utils.logging import setup_logging

    setup_logging(level="INFO" if args.verbose else "WARNING")
    name, yaml_path = _benchmark_name(args.benchmark)
    if yaml_path is not None and get_benchmark_spec(name).yaml_path != yaml_path:
        raise SystemExit(
            f"check-benchmark: benchmark name {name!r} in {yaml_path} is already used by "
            f"{get_benchmark_spec(name).yaml_path}; rename `benchmark:` in your benchmark.yaml"
        )

    if not args.reward and get_benchmark_spec(name).process_request is None:
        # No judge hooks: the benchmark is scored by a reward model, and a canned judge reply has nothing to go to.
        print(f"check-benchmark {name}: no process_request hook, so it is checked with the dummy reward model")
        args.reward = True
    judge = None if args.reward else CannedJudge(args.reply)
    factories = Factories() if judge is None else Factories(scorer=lambda _run: MLLMJudgeEvaluator(judge))
    failures: list[BaseException] = []

    def record(run: RunConfig, exc: BaseException) -> None:
        report_failure(logger, f"check-benchmark {run.benchmark} failed", exc)
        failures.append(exc)

    with tempfile.TemporaryDirectory(prefix="img_eval_check_") as tmp:
        output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else Path(tmp) / "out"
        try:
            run = load_launch_config(_write_launch(Path(tmp), name, output_dir, args)).runs[0]
        except ValueError as exc:
            parser.error(str(exc))
        run_generation([run], factories=factories, on_error=record)
        if not failures:
            run_evaluation([run], factories=factories, on_error=record)
            if failures and judge is not None and judge.requests:
                # A benchmark may fail on replies it cannot score: say which reply it got and how to give another.
                print(
                    f"check-benchmark {name}: the judge requests were answered with the canned reply "
                    f"{judge.describe_replies()}; if the benchmark failed because it cannot score that reply, pass "
                    "--reply with an answer in the format it expects"
                )
        if failures:
            return 1
        return _report(run, judge, keep=args.output_dir is not None)
