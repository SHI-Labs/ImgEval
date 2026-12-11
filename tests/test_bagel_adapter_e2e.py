"""bagel's `device_map: auto` builds its device map from the memory of the visible GPUs and the dtype it loads, and
offloads what does not fit into a directory of the process's own."""

from __future__ import annotations

import socket
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from img_eval.models import bagel


def test_device_map_auto_reads_each_gpu_s_total_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """With `device_map: auto` and two or more visible GPUs in one process, the adapter gives accelerate each GPU's
    memory, read from torch's device properties (`total_memory`, in bytes), less what a run needs there besides the
    weights (8 GiB on the first GPU, which also runs the autoencoder, 3 GiB on the others), and the dtype it loads."""
    gib = 1024**3
    # What torch.cuda.get_device_properties returns has `total_memory` (bytes) and no `total_mem`.
    properties = {0: SimpleNamespace(total_memory=80 * gib), 1: SimpleNamespace(total_memory=24 * gib)}
    asked: dict[str, Any] = {}

    def infer_auto_device_map(
        model: object, max_memory: dict, no_split_module_classes: list[str], dtype: torch.dtype
    ) -> dict:
        asked.update(max_memory=max_memory, no_split=no_split_module_classes, dtype=dtype)
        return {"language_model.model.embed_tokens": 0, "time_embedder": 1, "language_model.model.layers.0": 1}

    monkeypatch.setattr(bagel.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(bagel.torch.cuda, "get_device_properties", lambda index: properties[index])
    monkeypatch.setattr(bagel, "infer_auto_device_map", infer_auto_device_map)

    device_map = bagel._build_runtime_device_map(
        object(), "cuda:0", world_size=1, device_map_mode="auto", dtype=torch.bfloat16
    )

    assert asked["max_memory"] == {0: "72GiB", 1: "21GiB"}
    assert asked["dtype"] is torch.bfloat16

    # With `device: cuda:1` the autoencoder runs on the second GPU, which keeps the larger share free as well.
    bagel._build_runtime_device_map(object(), "cuda:1", world_size=1, device_map_mode="auto", dtype=torch.bfloat16)
    assert asked["max_memory"] == {0: "72GiB", 1: "16GiB"}
    # The modules upstream keeps together follow the token embedding's device; the rest stays where it was put.
    assert device_map == {
        "language_model.model.embed_tokens": 0,
        "time_embedder": 0,
        "language_model.model.layers.0": 1,
    }


@pytest.mark.parametrize(
    ("mode", "gpus", "world_size"),
    [("single", 2, 1), ("auto", 1, 1), ("auto", 2, 2)],
)
def test_one_device_unless_auto_in_one_process_with_several_gpus(
    monkeypatch: pytest.MonkeyPatch, mode: str, gpus: int, world_size: int
) -> None:
    """`single`, a single GPU, and a multi-process run (one GPU per Accelerate process) put the whole model on the
    process's device without asking for GPU properties."""

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("not called")

    monkeypatch.setattr(bagel.torch.cuda, "device_count", lambda: gpus)
    monkeypatch.setattr(bagel.torch.cuda, "get_device_properties", unexpected)
    monkeypatch.setattr(bagel, "infer_auto_device_map", unexpected)

    assert bagel._build_runtime_device_map(object(), "cuda:1", world_size, mode, torch.bfloat16) == {"": "cuda:1"}


def test_device_map_auto_sizes_the_model_in_the_dtype_it_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model built empty is float32. Sized in the bfloat16 it is loaded in, three 60 MiB layers fit on two GPUs
    that float32 sizes overflow to disk."""

    class Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(30 * 1024**2))  # 120 MiB in float32, 60 MiB in bfloat16

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.first, self.second, self.third = Layer(), Layer(), Layer()

    monkeypatch.setattr(bagel.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        bagel.torch.cuda, "get_device_properties", lambda index: SimpleNamespace(total_memory=7 * 1024**3)
    )
    real = bagel.infer_auto_device_map

    def with_small_gpus(model: torch.nn.Module, max_memory: dict, **kwargs: Any) -> dict:
        assert max_memory == {0: "4GiB", 1: "4GiB"}
        return real(model, max_memory={0: "130MiB", 1: "130MiB", "cpu": "1MiB"}, **kwargs)

    monkeypatch.setattr(bagel, "infer_auto_device_map", with_small_gpus)

    def device_map(dtype: torch.dtype) -> dict:
        return bagel._build_runtime_device_map(Model(), "cuda:0", world_size=1, device_map_mode="auto", dtype=dtype)

    assert device_map(torch.bfloat16) == {"first": 0, "second": 1, "third": 1}
    assert device_map(torch.float32) == {"first": 1, "second": "disk", "third": "disk"}


def _entries(root: Path) -> list[str]:
    return sorted(path.name for path in root.iterdir())


def test_every_run_offloads_into_a_directory_of_its_own_and_removes_it(tmp_path: Path) -> None:
    """Two runs that shared one offload folder overwrote each other's files."""
    first, second = bagel._OffloadDir(tmp_path), bagel._OffloadDir(tmp_path)

    assert first.path != second.path and first.path.is_dir() and second.path.is_dir()
    assert first.path.parent == second.path.parent == tmp_path
    (first.path / "layer.dat").write_bytes(b"weights")

    first.remove()
    assert _entries(tmp_path) == [second.path.name, f"{second.path.name}.lock"]  # the other run's is untouched
    first.remove()  # removing twice is harmless

    model = bagel.BagelModel.__new__(bagel.BagelModel)
    model._offload = second
    model.close()
    assert _entries(tmp_path) == []
    bagel.BagelModel.__new__(bagel.BagelModel).close()  # a model that never offloaded has nothing to remove


def test_the_directory_goes_when_the_process_exits_without_closing_the_model(tmp_path: Path) -> None:
    code = "import sys; from pathlib import Path; from img_eval.models import bagel\n"
    code += "keep = bagel._OffloadDir(Path(sys.argv[1])); (keep.path / 'layer.dat').write_bytes(b'weights')\n"
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, timeout=300)

    assert _entries(tmp_path) == []


def test_what_a_killed_run_left_is_removed_by_the_next_run(tmp_path: Path) -> None:
    """A killed process cannot clean up. Its lock file is no longer held, which the next run on the machine sees."""
    code = textwrap.dedent(
        """
        import os, signal, sys
        from pathlib import Path
        from img_eval.models import bagel

        keep = bagel._OffloadDir(Path(sys.argv[1]))
        (keep.path / "layer.dat").write_bytes(b"weights")
        os.kill(os.getpid(), signal.SIGKILL)
        """
    )
    killed = subprocess.run([sys.executable, "-c", code, str(tmp_path)], timeout=300)
    assert killed.returncode == -9
    (left,) = [path for path in tmp_path.iterdir() if path.is_dir()]
    assert (left / "layer.dat").exists() and (tmp_path / f"{left.name}.lock").exists()

    alive = bagel._OffloadDir(tmp_path)  # a run that is still going: its lock is held
    following = bagel._OffloadDir(tmp_path)

    assert _entries(tmp_path) == sorted(
        [alive.path.name, f"{alive.path.name}.lock", following.path.name, f"{following.path.name}.lock"]
    )


def test_folders_that_are_not_known_to_be_abandoned_are_left_alone(tmp_path: Path) -> None:
    """Another machine's run (a shared home: its lock may not be visible here) and a folder without a lock file."""
    (tmp_path / "111-aaaa").mkdir()
    (tmp_path / "111-aaaa.lock").write_text(f"not-{socket.gethostname()}", encoding="utf-8")
    (tmp_path / "rank0").mkdir()

    run = bagel._OffloadDir(tmp_path)

    assert _entries(tmp_path) == sorted(["111-aaaa", "111-aaaa.lock", "rank0", run.path.name, f"{run.path.name}.lock"])
