"""Ctrl-C ends img_eval with exit status 130, like any command-line program, whatever libraries the run has loaded;
SIGTERM ends it with 143. Either way the last line says which it was: on the console, and in the run log of every
benchmark the run had not finished.

Python gives an interrupted program that status itself, by re-raising SIGINT once it has shut down. In the tested GPU
stack that does not happen once torch's compiler module is loaded (diffusers and most reward backends load it): its
exit hook makes the interpreter forget the interrupt, and the process would end with status 1. img_eval therefore
ends an interrupted run explicitly.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.golden_support import GOLDEN_DIR, REPO_ROOT

# The dummy model, slow enough on an edit to be interrupted while it generates the second of three benchmarks.
_SLOW_MODEL = '''
import os
import time
from pathlib import Path

from img_eval.models.dummy import DummyModel


class SlowModel(DummyModel):
    def generate(self, requests):
        if requests[0].conditioning_images:
            Path(os.environ["GENERATING"]).write_text("generating", encoding="utf-8")
            time.sleep(60)
        return super().generate(requests)
'''
_REWARD = "evaluator_config: {reward_model_config: {backend: dummy, config_path: reward.yaml}}"


@pytest.mark.parametrize(
    ("sent", "last_line", "evaluation", "finished"),
    [
        # Nothing is evaluated: the benchmark whose images were all generated before the signal is finished.
        pytest.param(signal.SIGINT, "Interrupted", "", ["golden_t2i"], id="ctrl_c_without_evaluation"),
        # Its evaluation was still to come: no benchmark is finished.
        pytest.param(signal.SIGTERM, "Terminated", _REWARD, [], id="sigterm_before_evaluation"),
    ],
)
def test_a_stopped_run_says_how_it_ended_and_exits_with_the_signals_status(
    tmp_path: Path, sent: signal.Signals, last_line: str, evaluation: str, finished: list[str]
) -> None:
    (tmp_path / "slow_model.py").write_text(_SLOW_MODEL, encoding="utf-8")
    benchmarks = ["golden_t2i", "golden_edit", "golden_multiturn"]  # stopped in the second: the third never started
    launch = tmp_path / "launch.yaml"
    launch.write_text(
        "generation: {model_name: slow, model_path: none, adapter: 'slow_model:SlowModel'}\n"
        f"general: {{skip_evaluation: {str(not evaluation).lower()}, output_dir: {tmp_path / 'out'}, "
        f"dataset_dir: {tmp_path / 'datasets'}}}\n"
        f"evaluation: {{benchmark: [{', '.join(benchmarks)}], {evaluation}}}\n",
        encoding="utf-8",
    )
    generating = tmp_path / "generating"
    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_INTERNAL_")}
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")])),
            "IMG_EVAL_BENCHMARK_PATHS": str(GOLDEN_DIR / "benchmarks"),
            "CUDA_VISIBLE_DEVICES": "",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "GENERATING": str(generating),
        }
    )
    # Its own process group, signalled as a whole: what Ctrl-C does to the foreground job of a terminal.
    proc = subprocess.Popen(
        [sys.executable, "-m", "img_eval.cli", str(launch)],
        cwd=REPO_ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 240
        while not generating.exists():
            assert proc.poll() is None and time.monotonic() < deadline, "the run never started to generate"
            time.sleep(0.05)
        os.killpg(proc.pid, sent)
        _, stderr = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
    # An exit status, set by img_eval: Python's own ending would show as -SIGINT here (killed by the signal).
    assert proc.returncode == 128 + sent, stderr[-2000:]
    assert stderr.rstrip().endswith(last_line) and "Traceback" not in stderr
    # The run log of a benchmark without results ends with the same word; a finished benchmark's log does not have it.
    for benchmark in benchmarks:
        lines = (tmp_path / "out/runs/slow/none" / benchmark / "run.log").read_text(encoding="utf-8").splitlines()
        said = [line for line in lines if " ERROR " in line and line.endswith(f" {last_line}")]
        assert said == ([] if benchmark in finished else lines[-1:]), (benchmark, lines[-3:])
