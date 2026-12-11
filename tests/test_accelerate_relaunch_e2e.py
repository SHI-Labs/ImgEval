"""Multi-GPU runs relaunch this CLI under Accelerate with the interpreter that runs it, and stop it when interrupted.

Accelerate is resolved relative to the active Python interpreter rather than PATH lookup, so runs executed
without an activated virtual environment (cron, Slurm, services) do not fail or invoke an external binary.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from img_eval import cli
from img_eval.config import load_launch_config
from tests.golden_support import GOLDEN_DIR, REPO_ROOT, run_cli, write_launch

_DRIVER = '''
import json
import subprocess
import sys
from pathlib import Path

from img_eval import cli
from img_eval.config import load_launch_config

commands = []


class Recorded:
    def __init__(self, command, **kwargs):
        commands.append(command)

    def wait(self, timeout=None):
        return 0


cli.subprocess.Popen = Recorded
launch = load_launch_config(sys.argv[1])
cli._relaunch("generation", tuple(launch.runs), launch, "INFO", Path(sys.argv[2]))
print(json.dumps(commands))
'''


def test_multi_gpu_workers_start_with_this_interpreter(tmp_path: Path) -> None:
    launch = write_launch(tmp_path, [], benchmarks="golden_t2i", images_per_prompt=1)
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_INTERNAL_")}
    env.update(
        {
            "PATH": "/usr/bin:/bin",  # no venv on PATH, as when the venv's img_eval is run by its full path
            "IMG_EVAL_BENCHMARK_PATHS": str(GOLDEN_DIR / "benchmarks"),
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        }
    )
    proc = subprocess.run(
        [sys.executable, str(driver), str(launch), str(tmp_path / "done")],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr

    [command] = json.loads(proc.stdout.strip().splitlines()[-1])
    assert command[:3] == [sys.executable, "-m", "accelerate.commands.launch"]
    assert command[-3:] == ["-m", "img_eval.cli", str(launch)]
    # A free port for each launch: with Accelerate's default port (29500), two launches on one machine collide.
    port = int(command[command.index("--main_process_port") + 1])
    assert port not in (0, 29500)
    with socket.socket() as sock:
        sock.bind(("", port))
    started = subprocess.run(command[:3] + ["--help"], env=env, capture_output=True, text=True, timeout=300)
    assert started.returncode == 0 and "--num_processes" in started.stdout


# Stands in for the Accelerate launcher: on SIGTERM it has work to do (stopping its workers) before it exits.
_LAUNCHER = '''
import signal
import sys
import time
from pathlib import Path


def stop(signum, frame):
    Path(sys.argv[1]).write_text("stopped", encoding="utf-8")
    sys.exit(0)


signal.signal(signal.SIGTERM, stop)
Path(sys.argv[2]).write_text("ready", encoding="utf-8")
time.sleep(300)
'''

_INTERRUPTED_DRIVER = '''
import os
import signal
import sys
from pathlib import Path

from img_eval import cli

signal.signal(signal.SIGTERM, cli._exit_on_sigterm)
cli._run_launcher([sys.executable, *sys.argv[1:]], dict(os.environ), Path.cwd())
'''


def test_sigterm_stops_the_launcher_before_this_process_exits(tmp_path: Path) -> None:
    """The launcher gets SIGTERM and the time to stop its workers; killed outright, it would leave them on the GPUs."""
    launcher, driver = tmp_path / "launcher.py", tmp_path / "driver.py"
    launcher.write_text(_LAUNCHER, encoding="utf-8")
    driver.write_text(_INTERRUPTED_DRIVER, encoding="utf-8")
    stopped, ready = tmp_path / "stopped", tmp_path / "ready"
    proc = subprocess.Popen([sys.executable, str(driver), str(launcher), str(stopped), str(ready)], cwd=REPO_ROOT)
    try:
        deadline = time.monotonic() + 120
        while not ready.exists():
            assert proc.poll() is None and time.monotonic() < deadline, "the launcher never started"
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=60) == 128 + signal.SIGTERM
    finally:
        if proc.poll() is None:
            proc.kill()
    assert stopped.read_text(encoding="utf-8") == "stopped"


# The dummy model, whose "provider" refuses every image of the documents named in REFUSE_DOCS.
_REFUSING_MODEL = '''
import os

from img_eval.inference.base import Refusal
from img_eval.models.dummy import DummyModel


class RefusingModel(DummyModel):
    def generate(self, requests):
        refused = {int(token) for token in os.environ.get("REFUSE_DOCS", "").split(",") if token}
        return [
            Refusal("content_policy_violation: the prompt was blocked")
            if request.metadata["doc_index"] in refused
            else image
            for request, image in zip(requests, super().generate(requests))
        ]
'''


def test_the_parent_closes_the_generation_of_a_benchmark_that_needs_no_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Before it launches workers, the parent of a multi-GPU run looks at what is left to generate. When nothing is,
    no worker runs that benchmark's generation and the parent says what the main worker would have said. With
    keep_refusals the images that were refused do not exist: the log must not read "All images already exist", and
    the closing warning names them."""
    (tmp_path / "refusing_model.py").write_text(_REFUSING_MODEL, encoding="utf-8")
    launch = write_launch(tmp_path, [], benchmarks="golden_t2i", images_per_prompt=1)
    launch.write_text(
        launch.read_text(encoding="utf-8").replace(
            "  model_name: dummy\n",
            "  model_name: refusing\n  adapter: refusing_model:RefusingModel\n  keep_refusals: true\n",
        ),
        encoding="utf-8",
    )
    pythonpath = os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")]))
    run_cli(launch, {"PYTHONPATH": pythonpath, "REFUSE_DOCS": "1"})

    monkeypatch.setenv("IMG_EVAL_BENCHMARK_PATHS", str(GOLDEN_DIR / "benchmarks"))
    (run,) = load_launch_config(launch).runs
    with caplog.at_level(logging.INFO):
        assert cli._pending_images(run) == 0
    log = "\n".join(record.getMessage() for record in caplog.records)
    assert "[GENERATION] No image is left to request; skipping Accelerate launch" in log
    assert "All images already exist" not in log
    assert "[GENERATION] 1 of 4 images were refused by the model's provider and do not exist (doc-000001-0)" in log
    assert "does not ask for them again (keep_refusals: true)" in log
    assert log.rstrip().endswith("[GENERATION] DONE images=3")


# The parent of a two-GPU run on CPU: the workers' part runs in this process, and Ctrl-C arrives (as it does in the
# parent while it waits for its workers) during the first edit, which is the second benchmark.
_STOPPED_RUN = '''
import os
import sys

from img_eval import cli
from img_eval.models.dummy import DummyModel


class StoppedModel(DummyModel):
    def generate(self, requests):
        if requests[0].conditioning_images:
            raise KeyboardInterrupt
        return super().generate(requests)


def relaunch_in_process(phase, runs, launch, log_level, done_dir):
    os.environ["IMG_EVAL_INTERNAL_DONE_DIR"] = str(done_dir)
    try:
        cli._run_worker(launch, phase, ",".join(run.benchmark for run in runs))
    finally:
        os.environ.pop("IMG_EVAL_INTERNAL_DONE_DIR", None)


cli._relaunch = relaunch_in_process
cli.visible_cuda_device_count = lambda: 2
cli.main([sys.argv[1]])
'''


def test_the_parent_of_stopped_workers_says_so_in_the_logs_of_the_benchmarks_they_did_not_finish(
    tmp_path: Path,
) -> None:
    """The workers of a step leave a mark for every benchmark they finish. When the run is stopped, the parent writes
    how it ended into the run logs of the others: the benchmark the workers were in, and the one they never began."""
    (tmp_path / "stopped_run.py").write_text(_STOPPED_RUN, encoding="utf-8")
    launch = tmp_path / "launch.yaml"
    launch.write_text(
        "generation: {model_name: stopped, model_path: none, adapter: 'stopped_run:StoppedModel'}\n"
        f"general: {{num_gpu: 2, skip_evaluation: true, output_dir: {tmp_path / 'out'}, "
        f"dataset_dir: {tmp_path / 'datasets'}}}\n"
        "evaluation: {benchmark: [golden_t2i, golden_edit, golden_multiturn]}\n",
        encoding="utf-8",
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith("IMG_EVAL_INTERNAL_")}
    env.update(
        {
            "IMG_EVAL_BENCHMARK_PATHS": str(GOLDEN_DIR / "benchmarks"),
            "PYTHONPATH": os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")])),
            "CUDA_VISIBLE_DEVICES": "",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
        }
    )
    proc = subprocess.run(
        [sys.executable, str(tmp_path / "stopped_run.py"), str(launch)],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False, timeout=240,
    )
    assert proc.returncode == 128 + signal.SIGINT, proc.stderr[-2000:]
    assert proc.stderr.rstrip().endswith("Interrupted")

    def last_line(benchmark: str) -> str:
        log = tmp_path / "out/runs/stopped/none" / benchmark / "run.log"
        return log.read_text(encoding="utf-8").splitlines()[-1]

    assert last_line("golden_t2i").endswith("[GENERATION] DONE images=4")
    assert last_line("golden_edit").endswith(" Interrupted")
    assert last_line("golden_multiturn").endswith(" Interrupted")
