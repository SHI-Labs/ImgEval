"""With `HF_HUB_OFFLINE=1`, an adapter whose model diffusers can only load by repository id with the Hub's help
loads it from the cached snapshot's directory instead."""

from __future__ import annotations

from pathlib import Path

import huggingface_hub
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from img_eval.models._diffusers import cached_snapshot_when_offline


def cache_with_snapshot(cache: Path, repo: str = "org/model", commit: str = "0123abc") -> Path:
    """A Hub cache directory that holds one snapshot of ``repo``, as a download leaves it; returns the snapshot."""
    repo_dir = cache / f"models--{repo.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (snapshot / "model_index.json").write_text("{}", encoding="utf-8")
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(commit, encoding="utf-8")
    return snapshot


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)


@pytest.fixture
def online(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)


def test_online_the_repository_id_is_used_as_it_is(online: None, tmp_path: Path) -> None:
    cache_with_snapshot(tmp_path)

    assert cached_snapshot_when_offline("org/model", {"cache_dir": str(tmp_path)}) == "org/model"


def test_offline_a_cached_repository_becomes_its_snapshot_directory(offline: None, tmp_path: Path) -> None:
    snapshot = cache_with_snapshot(tmp_path)

    assert Path(cached_snapshot_when_offline("org/model", {"cache_dir": str(tmp_path)})) == snapshot


def test_offline_a_directory_stays_the_directory(offline: None, tmp_path: Path) -> None:
    assert cached_snapshot_when_offline(str(tmp_path)) == str(tmp_path)


def test_offline_a_repository_that_is_not_cached_says_so(offline: None, tmp_path: Path) -> None:
    with pytest.raises(LocalEntryNotFoundError, match="org/missing|outgoing traffic|local_files_only"):
        cached_snapshot_when_offline("org/missing", {"cache_dir": str(tmp_path)})
