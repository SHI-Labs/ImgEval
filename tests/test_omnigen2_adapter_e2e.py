"""The OmniGen2 variant of `omnigen` runs upstream's code from `repo_path`. A stand-in repository with upstream's
import layout shows which of upstream's implementations the adapter ends up with."""

from __future__ import annotations

import logging
import sys
import textwrap
import types
import warnings
from collections.abc import Iterator
from importlib.machinery import ModuleSpec
from pathlib import Path

import huggingface_hub
import pytest
import torch

from img_eval.models.omnigen import OmniGenModel
from tests.test_offline_model_loading_e2e import cache_with_snapshot

# As upstream: availability is computed once in utils/import_utils.py, and the model modules choose their
# implementations when they are imported.
FILES = {
    "omnigen2/utils/import_utils.py": """
        import importlib.util

        _triton_available = True
        _flash_attn_available = importlib.util.find_spec("flash_attn") is not None

        def is_triton_available():
            return _triton_available

        def is_flash_attn_available():
            return _flash_attn_available
    """,
    "omnigen2/ops/triton/layer_norm.py": """
        import torch

        class RMSNorm(torch.nn.Module):  # stands for the Triton kernel
            def __init__(self, hidden_size):
                super().__init__()
    """,
    "omnigen2/models/transformers/transformer_omnigen2.py": """
        import warnings

        import torch

        from ...utils.import_utils import is_flash_attn_available, is_triton_available

        if is_triton_available():
            from ...ops.triton.layer_norm import RMSNorm
        else:
            from torch.nn import RMSNorm
            warnings.warn("Cannot import triton, install triton to use fused RMSNorm for better performance")

        class OmniGen2AttnProcessorFlash2Varlen:
            def __init__(self):
                if not is_flash_attn_available():
                    raise ImportError("OmniGen2AttnProcessorFlash2Varlen requires flash_attn.")

        class OmniGen2AttnProcessor:
            pass

        class OmniGen2Transformer2DModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = RMSNorm(4)
                self.attn = torch.nn.Identity()
                try:
                    self.attn.processor = OmniGen2AttnProcessorFlash2Varlen()
                except ImportError:
                    self.attn.processor = OmniGen2AttnProcessor()

            @classmethod
            def from_pretrained(cls, model_path, **kwargs):
                model = cls()
                model.loaded_from = model_path
                return model
    """,
    "omnigen2/models/transformers/__init__.py": """
        from .transformer_omnigen2 import OmniGen2Transformer2DModel
    """,
    "omnigen2/pipelines/omnigen2/pipeline_omnigen2.py": """
        class OmniGen2Pipeline:
            @classmethod
            def from_pretrained(cls, model_path, **kwargs):
                return cls()

            def to(self, device):
                return self

            def set_progress_bar_config(self, **kwargs):
                pass

            def __call__(self, prompt=None, negative_prompt=None, width=None, height=None, num_inference_steps=None,
                         text_guidance_scale=None, image_guidance_scale=None, input_images=None, generator=None,
                         num_images_per_prompt=1):
                raise AssertionError("not called")
    """,
}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    for name, source in FILES.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source), encoding="utf-8")
    for package in {path.parent for path in tmp_path.rglob("*.py")} | {tmp_path / "omnigen2" / "models"}:
        (package / "__init__.py").touch()
    monkeypatch.setattr(sys, "path", list(sys.path))
    yield tmp_path
    for name in [name for name in sys.modules if name == "omnigen2" or name.startswith("omnigen2.")]:
        del sys.modules[name]


def _build(repo: Path) -> OmniGenModel:
    return OmniGenModel("omnigen", "OmniGen2/OmniGen2", repo_path=str(repo), device="cpu")


def test_omnigen2_runs_torch_s_rms_norm_not_the_triton_kernel(repo: Path) -> None:
    """The Triton kernel picks its configuration by timing, so one seed would draw one of several image sets."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _build(repo)

    assert type(model.pipeline.transformer.norm) is torch.nn.RMSNorm
    assert not [str(w.message) for w in caught if "triton" in str(w.message)]  # upstream's advice to install it


def _flash_attn_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "flash-attn" in r.getMessage()]


def test_without_flash_attn_the_log_names_what_omnigen2_runs_instead(
    repo: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Upstream swaps its attention processor and SwiGLU without a word when flash-attn cannot be imported."""
    monkeypatch.setitem(sys.modules, "flash_attn", None)  # `import flash_attn` fails, as if it were not installed

    _build(repo)

    assert _flash_attn_warnings(caplog) == [
        "omnigen: flash-attn cannot be imported, so OmniGen2 runs OmniGen2AttnProcessor and its own SwiGLU in place "
        "of the flash-attn ones: the images differ from those drawn with flash-attn"
    ]


def test_with_flash_attn_there_is_no_such_warning(
    repo: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    installed = types.ModuleType("flash_attn")
    installed.__spec__ = ModuleSpec("flash_attn", None)
    monkeypatch.setitem(sys.modules, "flash_attn", installed)

    model = _build(repo)

    assert type(model.pipeline.transformer.attn.processor).__name__ == "OmniGen2AttnProcessorFlash2Varlen"
    assert _flash_attn_warnings(caplog) == []


def test_a_transformer_built_with_triton_modules_is_refused(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Upstream's modules choose when they are first imported: imported before the adapter, they keep Triton."""
    monkeypatch.syspath_prepend(str(repo))
    import omnigen2.models.transformers.transformer_omnigen2  # noqa: F401

    with pytest.raises(RuntimeError, match=r"built with Triton modules \(RMSNorm\)"):
        _build(repo)


@pytest.mark.parametrize("offline", [False, True])
def test_offline_the_transformer_loads_from_the_cached_snapshot_s_directory(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory, offline: bool
) -> None:
    """The transformer's weights are sharded: by repository id, diffusers asks the Hub which shards the repository
    has, cached or not. With `HF_HUB_OFFLINE=1` the adapter hands it the cached snapshot's directory."""
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", offline)
    cache = tmp_path_factory.mktemp("hub")
    snapshot = cache_with_snapshot(cache, repo="OmniGen2/OmniGen2")

    model = OmniGenModel(
        "omnigen", "OmniGen2/OmniGen2", repo_path=str(repo), device="cpu",
        pipeline_load_kwargs={"cache_dir": str(cache)},
    )

    assert model.pipeline.transformer.loaded_from == (str(snapshot) if offline else "OmniGen2/OmniGen2")
