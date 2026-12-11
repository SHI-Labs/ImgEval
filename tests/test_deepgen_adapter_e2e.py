"""`deepgen` loads a pipeline class from the model's repository. A stand-in with that pipeline's way of loading its
language model shows what the adapter reports."""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import pytest

from img_eval.models import deepgen
from tests.test_offline_model_loading_e2e import cache_with_snapshot


class _Pipeline:
    """As the repository's pipeline: the language model loads with flash_attention_2 and, if that fails, with sdpa."""

    _extras_loaded = False

    loaded_from: str = ""

    @classmethod
    def from_pretrained(cls, model_path: str, **kwargs: Any) -> _Pipeline:
        cls.loaded_from = model_path
        return cls()

    def _load_extras(self, vlm_model_path: str | None = None, attn_implementation: str = "flash_attention_2") -> None:
        try:
            self.lmm = self._load_language_model(attn_implementation)
        except Exception:
            self.lmm = self._load_language_model("sdpa")

    @staticmethod
    def _load_language_model(attn_implementation: str) -> Any:
        if attn_implementation == "flash_attention_2":
            import flash_attn  # noqa: F401
        return SimpleNamespace(config=SimpleNamespace(_attn_implementation=attn_implementation))

    def to(self, device: Any) -> _Pipeline:
        return self

    def set_progress_bar_config(self, **kwargs: Any) -> None:
        pass

    def __call__(self, prompt=None, image=None, negative_prompt=None, height=None, width=None,
                 num_inference_steps=None, guidance_scale=None, generator=None, num_images_per_prompt=1) -> Any:
        raise AssertionError("not called")


@pytest.fixture
def build(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(deepgen.DiffusionPipeline, "from_pretrained", _Pipeline.from_pretrained)

    def _build(**kwargs: Any) -> deepgen.DeepGenModel:
        return deepgen.DeepGenModel("deepgen", "org/model", device="cpu", **kwargs)

    return _build


def _flash_attn_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "flash-attn" in r.getMessage()]


def test_without_flash_attn_the_log_names_the_attention_in_use(
    build: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The pipeline falls back to sdpa without a word, and the images are not the ones flash-attn draws."""
    monkeypatch.setitem(sys.modules, "flash_attn", None)  # `import flash_attn` fails, as if it were not installed

    model = build()

    assert model.pipeline.lmm.config._attn_implementation == "sdpa"
    assert _flash_attn_warnings(caplog) == [
        "deepgen: the language model runs attn_implementation=sdpa, not flash_attention_2 (flash-attn cannot be "
        "imported): the images differ from those drawn with flash-attn"
    ]


def test_with_flash_attn_there_is_no_such_warning(
    build: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))

    model = build()

    assert model.pipeline.lmm.config._attn_implementation == "flash_attention_2"
    assert _flash_attn_warnings(caplog) == []


def test_an_implementation_the_launch_file_asks_for_is_not_reported(
    build: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "flash_attn", None)

    model = build(attn_implementation="sdpa")

    assert model.pipeline.lmm.config._attn_implementation == "sdpa"
    assert _flash_attn_warnings(caplog) == []


@pytest.mark.parametrize("offline", [False, True])
def test_offline_the_pipeline_loads_from_the_cached_snapshot_s_directory(
    build: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, offline: bool
) -> None:
    """By repository id, diffusers asks the Hub for the revision before it loads the repository's pipeline code,
    cached or not: with `HF_HUB_OFFLINE=1` the adapter hands it the cached snapshot's directory."""
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", offline)
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))
    snapshot = cache_with_snapshot(tmp_path)

    build(pipeline_load_kwargs={"cache_dir": str(tmp_path)})

    assert _Pipeline.loaded_from == (str(snapshot) if offline else "org/model")
