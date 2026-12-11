"""A benchmark whose dataset the Hub does not serve (rate limit, server error, gated or missing repository) fails
with that as its cause.

When a request to the Hub fails, the `datasets` library looks for the dataset in its cache, and the exception chain
then ends with that search: "Dataset ... is not cached in ...", for a dataset that was never downloaded. The run's
last line names the root cause, so it must name the Hub's reply. A local server stands in for the Hub.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from tests.golden_support import run_cli, write_hub_cache_entry, write_launch

_BENCHMARK_YAML = """
benchmark: hub_dataset
dataset:
  path: some-org/some-dataset
  split: test
doc_to_generation_plan: !function utils.doc_to_generation_plan
"""
_BENCHMARK_UTILS = '''
def doc_to_generation_plan(doc):
    return [{"prompt": doc["prompt"], "images": []}]
'''


class _HubHandler(BaseHTTPRequestHandler):
    """Answers every request with the server's ``status``; with ``card_missing``, the dataset card is reported as
    absent first (a normal reply), so that the client goes on to the API call that gets ``status``."""

    def _reply(self) -> None:
        status, headers = self.server.status, {}  # type: ignore[attr-defined]
        if self.server.card_missing and self.path.endswith("/README.md"):  # type: ignore[attr-defined]
            status, headers = 404, {"X-Error-Code": "EntryNotFound"}
        elif status == 404:
            headers = {"X-Error-Code": "RepoNotFound"}
        elif status == 401:
            headers = {"X-Error-Code": "GatedRepo"}  # how the Hub marks a gated repository
        elif status == 429:
            headers = {"Retry-After": "0"}  # the client's retries then take seconds, not half a minute
        body = b'{"error": "We had to rate limit you."}' if status == 429 else b'{"error": "no"}'
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    do_GET = do_HEAD = do_POST = _reply

    def log_message(self, format: str, *args: Any) -> None:
        pass


@contextmanager
def _hub(status: int, card_missing: bool) -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HubHandler)
    server.status, server.card_missing = status, card_missing  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _run(tmp_path: Path, status: int, card_missing: bool) -> tuple[str, str]:
    """Run a benchmark whose dataset is on the Hub against the fake Hub; returns (endpoint, stderr)."""
    bench = tmp_path / "benchmarks" / "hub_dataset"
    bench.mkdir(parents=True)
    (bench / "benchmark.yaml").write_text(_BENCHMARK_YAML, encoding="utf-8")
    (bench / "utils.py").write_text(_BENCHMARK_UTILS, encoding="utf-8")
    launch = write_launch(tmp_path, [], benchmarks="hub_dataset", images_per_prompt=1)
    with _hub(status, card_missing) as endpoint:
        env = {
            "IMG_EVAL_BENCHMARK_PATHS": str(bench.parent),
            "HF_ENDPOINT": endpoint,
            "HF_HUB_OFFLINE": "0",
            "HF_DATASETS_OFFLINE": "0",
            # No token of this machine goes to the stand-in.
            "HF_HOME": str(tmp_path / "hf_home"),
            "HF_TOKEN": "",
            "HUGGING_FACE_HUB_TOKEN": "",
        }
        proc = run_cli(launch, env, expect_success=False)
    assert proc.returncode == 1
    assert "Failed to load HuggingFace dataset 'some-org/some-dataset' split='test'" in proc.stderr
    assert "Failed benchmarks (1/1): hub_dataset" in proc.stderr
    return endpoint, proc.stderr


def _root_cause(stderr: str) -> str:
    (line,) = [line for line in stderr.splitlines() if "==> Root cause:" in line]
    return line.split("==> Root cause: ", 1)[1]


@pytest.mark.parametrize(
    ("status", "card_missing", "path"),
    [
        # The dataset card is served and the API call that follows is rate limited: the library re-raises the HTTP
        # error from inside its cache search, which leaves "is not cached" at the end of the chain.
        (429, True, "/api/datasets/some-org/some-dataset"),
        # The first request is rate limited: the library reports a file it could not find and hides the reply.
        (429, False, "/datasets/some-org/some-dataset/resolve/main/README.md"),
        (503, True, "/api/datasets/some-org/some-dataset"),
    ],
)
def test_a_hub_rate_limit_or_outage_is_named_as_the_root_cause(
    tmp_path: Path, status: int, card_missing: bool, path: str
) -> None:
    endpoint, stderr = _run(tmp_path, status, card_missing)
    reason = {429: "Too Many Requests (a rate limit: run again later)", 503: "Service Unavailable"}[status]
    answered = f"The Hugging Face Hub answered HTTP {status} {reason} for {endpoint}{path}"
    assert _root_cause(stderr) == f"ConnectionError: {answered}"


@pytest.mark.parametrize(
    ("status", "card_missing", "root_cause"),
    [
        # A gated dataset without a token that may read it: 401, marked as gated.
        (401, True, r"^GatedRepoError: 401 Client Error"),
        (401, False, r"^DatasetNotFoundError: Dataset 'some-org/some-dataset' is a gated dataset on the Hub"),
        # No such dataset.
        (404, True, r"^RepositoryNotFoundError: 404 Client Error"),
        (404, False, r"^DatasetNotFoundError: Dataset 'some-org/some-dataset' doesn't exist on the Hub"),
        # Refused without a reason: the library's own last word is a cache search and "check your connection";
        # the reply is behind them.
        (403, False, r"403 Forbidden"),
    ],
)
def test_a_gated_or_missing_dataset_is_named_as_the_root_cause(
    tmp_path: Path, status: int, card_missing: bool, root_cause: str
) -> None:
    """The library re-raises these replies after it has searched its cache, which leaves the cache miss behind them
    as a suppressed exception: the root cause is the reply, not "Dataset ... is not cached"."""
    _, stderr = _run(tmp_path, status, card_missing)
    assert re.search(root_cause, _root_cause(stderr)), _root_cause(stderr)
    assert "is not cached" not in _root_cause(stderr)


def test_a_reply_the_library_expects_is_not_reported_as_the_hub_failing(tmp_path: Path) -> None:
    """A 404 is how the library learns that a repository, a dataset card or a loading script does not exist; such a
    reply is part of the library's own search and is left to its error."""
    _, stderr = _run(tmp_path, 404, card_missing=True)
    assert "The Hugging Face Hub answered" not in stderr


@pytest.mark.parametrize("cached_is_pinned", [True, False])
def test_a_failing_hub_does_not_let_another_cached_revision_stand_in(tmp_path: Path, cached_is_pinned: bool) -> None:
    """When the Hub fails and the dataset is in the cache, the library loads the cache entry, whatever its revision,
    and warns. A benchmark pinned to the cached revision runs through a rate limit; one pinned to another revision
    fails instead of running on the cached one."""
    cached, other = "a" * 40, "b" * 40
    pinned = cached if cached_is_pinned else other
    write_hub_cache_entry(tmp_path / "cache", "some-org/some-dataset", cached, ["a cat", "a dog"])
    bench = tmp_path / "benchmarks" / "hub_dataset"
    bench.mkdir(parents=True)
    pinned_yaml = _BENCHMARK_YAML.replace("  split: test\n", f"  split: test\n  kwargs:\n    revision: {pinned}\n")
    (bench / "benchmark.yaml").write_text(pinned_yaml, encoding="utf-8")
    (bench / "utils.py").write_text(_BENCHMARK_UTILS, encoding="utf-8")
    launch = write_launch(tmp_path, [], benchmarks="hub_dataset", images_per_prompt=1, dataset_dir=tmp_path / "cache")
    with _hub(429, card_missing=False) as endpoint:
        env = {
            "IMG_EVAL_BENCHMARK_PATHS": str(bench.parent), "HF_ENDPOINT": endpoint, "HF_HUB_OFFLINE": "0",
            "HF_DATASETS_OFFLINE": "0", "HF_HOME": str(tmp_path / "hf_home"), "HF_TOKEN": "",
            "HUGGING_FACE_HUB_TOKEN": "",
        }
        proc = run_cli(launch, env, expect_success=False)
    log = " ".join(proc.stderr.split())
    images = list((tmp_path / "out" / "runs" / "dummy" / "none" / "hub_dataset" / "gen").glob("*.png"))

    assert "Using the latest cached version of the dataset since some-org/some-dataset couldn't be found" in log
    if cached_is_pinned:
        assert proc.returncode == 0 and len(images) == 2
        assert f"Loaded hub_dataset dataset=some-org/some-dataset revision={cached}" in log
    else:
        assert proc.returncode == 1 and not images
        assert (f"RuntimeError: Dataset some-org/some-dataset is pinned to revision {other}, but revision {cached} "
                "was loaded from the dataset cache.") in log
