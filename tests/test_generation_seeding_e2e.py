"""Generation is seeded: `generation.seed` (default 0) gives sample k of every prompt the seed `seed + k`.

Real adapters draw their noise either from the global random state (most autoregressive models) or from one
`torch.Generator` per request (the diffusers adapters, through `request_generators`). Two stand-in adapters do the
same with `torch.rand`, so the tests check what a user sees: the same launch config writes the same images on every
run, the samples of a prompt differ, and per-request generators make an image independent of the batch it ran in.
"""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pytest

from tests.golden_support import CONFIG_ROOT, GOLDEN_DIR, run_cli

_COMMON = '''
from __future__ import annotations

import torch
from PIL import Image

from img_eval.inference.base import BaseImageModel


def _image(values):
    return Image.fromarray((values.reshape(8, 8, 3) * 255).to(torch.uint8).numpy())
'''

_ADAPTERS = {
    "GlobalNoiseModel": _COMMON + '''

class GlobalNoiseModel(BaseImageModel):
    """Draws from the global random state."""

    def __init__(self, model_name, model_path, **kwargs):
        super().__init__(model_name, model_path)

    def generate(self, requests):
        return [_image(torch.rand(8 * 8 * 3)) for _ in requests]
''',
    "GeneratorNoiseModel": _COMMON + '''
from img_eval.models._diffusers import request_generators


class GeneratorNoiseModel(BaseImageModel):
    """Draws from one generator per request."""

    def __init__(self, model_name, model_path, **kwargs):
        super().__init__(model_name, model_path)

    def generate(self, requests):
        return [_image(torch.rand(8 * 8 * 3, generator=g)) for g in request_generators(requests, "cpu")]
''',
    "AttentionBackendModel": _COMMON + '''

class AttentionBackendModel(BaseImageModel):
    """Paints whether scaled_dot_product_attention may use cuDNN's kernels (white) or not (black)."""

    def __init__(self, model_name, model_path, **kwargs):
        super().__init__(model_name, model_path)

    def generate(self, requests):
        return [_image(torch.full((8 * 8 * 3,), float(torch.backends.cuda.cudnn_sdp_enabled()))) for _ in requests]
''',
}


def _generate(tmp_path: Path, name: str, adapter: str, *, batch_size: int, seed: int | None) -> dict[str, bytes]:
    """Runs generation only and returns the written images by file name."""
    pkg = tmp_path / "pkg"
    pkg.mkdir(exist_ok=True)
    module = adapter.lower()
    (pkg / f"{module}.py").write_text(_ADAPTERS[adapter], encoding="utf-8")
    out = tmp_path / name
    launch = tmp_path / f"{name}.yaml"
    launch.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: noise",
                "  model_path: none",
                f"  adapter: {module}:{adapter}",
                f"  batch_size: {batch_size}",
                "  images_per_prompt: 2",
                *([f"  seed: {seed}"] if seed is not None else []),
                "general:",
                "  skip_evaluation: true",
                f"  output_dir: {out}",
                f"  dataset_dir: {tmp_path / 'datasets'}",
                "evaluation:",
                "  benchmark: golden_t2i",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    run_cli(launch, {"PYTHONPATH": str(pkg), "IMG_EVAL_BENCHMARK_PATHS": str(GOLDEN_DIR / "benchmarks")})
    gen = out / "runs" / "noise" / "none" / "golden_t2i" / "gen"
    images = {path.name: path.read_bytes() for path in sorted(gen.glob("*.png"))}
    assert len(images) == 8  # 4 prompts x 2 samples
    return images


def _samples_differ(images: dict[str, bytes]) -> bool:
    by_prompt: dict[str, list[bytes]] = {}
    for name, data in images.items():
        by_prompt.setdefault(name.rsplit("-", 1)[0], []).append(data)
    return all(len(set(samples)) == len(samples) for samples in by_prompt.values())


def test_the_same_launch_config_writes_the_same_images(tmp_path: Path) -> None:
    """Running the same launch configuration with the same seed produces identical images."""
    first = _generate(tmp_path, "first", "GlobalNoiseModel", batch_size=2, seed=None)
    again = _generate(tmp_path, "again", "GlobalNoiseModel", batch_size=2, seed=0)  # seed 0 is the default
    other_seed = _generate(tmp_path, "other_seed", "GlobalNoiseModel", batch_size=2, seed=1)

    assert first == again
    assert _samples_differ(first)
    assert all(first[name] != other_seed[name] for name in first)


def test_per_request_generators_make_images_independent_of_the_batch(tmp_path: Path) -> None:
    """With one generator per request (the diffusers adapters), an image depends on its own seed only: batch size,
    and therefore multi-GPU sharding and resuming, do not change it."""
    one_by_one = _generate(tmp_path, "batch1", "GeneratorNoiseModel", batch_size=1, seed=5)
    batched = _generate(tmp_path, "batch3", "GeneratorNoiseModel", batch_size=3, seed=5)

    assert one_by_one == batched
    assert _samples_differ(one_by_one)


def test_models_generate_without_cudnn_attention(tmp_path: Path) -> None:
    """Disabling cuDNN attention ensures deterministic outputs across runs for autoregressive models
    that sample tokens."""
    from PIL import Image

    images = _generate(tmp_path, "attention", "AttentionBackendModel", batch_size=2, seed=None)

    for data in images.values():
        with Image.open(BytesIO(data)) as image:
            assert image.getextrema() == ((0, 0), (0, 0), (0, 0))


def test_run_manifest_records_the_seeds_and_the_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IMG_EVAL_RANDOM_SEED", raising=False)
    from img_eval.config import load_launch_config
    from img_eval.utils.run_manifest import build_run_manifest
    from img_eval.version import __version__

    launch = tmp_path / "launch.yaml"
    launch.write_text(
        "generation:\n  model_name: dummy\n  model_path: none\n  seed: 3\n"
        "evaluation:\n  benchmark: drawbench\n  evaluator_config:\n    reward_model_config:\n"
        "      backend: dummy\n      config_path: reward.yaml\n",
        encoding="utf-8",
    )
    (run,) = load_launch_config(launch, config_root=CONFIG_ROOT).runs
    manifest = build_run_manifest(run)

    assert manifest["model"]["seed"] == 3
    assert manifest["model"]["adapter_kwargs"] == {}
    assert manifest["benchmark"]["random_seed"] == 0
    assert manifest["env"]["img_eval_version"] == __version__
    assert json.dumps(manifest)  # serializable


def test_a_negative_seed_is_rejected(tmp_path: Path) -> None:
    from img_eval.config import load_launch_config

    launch = tmp_path / "launch.yaml"
    launch.write_text(
        "generation:\n  model_name: dummy\n  model_path: none\n  seed: -1\n"
        "general:\n  skip_evaluation: true\nevaluation:\n  benchmark: drawbench\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="seed"):
        load_launch_config(launch, config_root=CONFIG_ROOT)
