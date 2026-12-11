"""infinity returns RGB images.

Upstream's ``gen_one_img`` returns the image as HxWx3 uint8 in BGR order, the layout ``cv2.imwrite`` saves; the
adapter hands it to PIL, which takes RGB.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from img_eval.inference.base import Instance
from img_eval.models.infinity import InfinityModel

RED_BGR = (0, 0, 255)


def _stub_repo(monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]) -> None:
    """Stands in for the Infinity repository: the two modules the adapter imports from ``repo_path``."""

    def gen_one_img(infinity, vae, text_tokenizer, text_encoder, prompt, **kwargs: Any) -> torch.Tensor:
        calls.append({"prompt": prompt, **kwargs})
        (_, height, width) = kwargs["scale_schedule"][-1]
        return torch.tensor(RED_BGR, dtype=torch.uint8).repeat(height, width, 1)  # as upstream: BGR for cv2

    run_infinity = types.ModuleType("tools.run_infinity")
    run_infinity.gen_one_img = gen_one_img
    run_infinity.load_tokenizer = lambda t5_path: ("tokenizer", "text_encoder")
    run_infinity.load_visual_tokenizer = lambda args: "vae"
    run_infinity.load_transformer = lambda vae, args: "infinity"
    dynamic_resolution = types.ModuleType("infinity.utils.dynamic_resolution")
    dynamic_resolution.dynamic_resolution_h_w = {1.0: {"1M": {"scales": [(1, 1, 1), (1, 2, 2), (1, 4, 4)]}}}
    modules = {
        "tools": types.ModuleType("tools"),
        "tools.run_infinity": run_infinity,
        "infinity": types.ModuleType("infinity"),
        "infinity.utils": types.ModuleType("infinity.utils"),
        "infinity.utils.dynamic_resolution": dynamic_resolution,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "path", list(sys.path))  # the adapter prepends repo_path


def test_infinity_converts_upstream_bgr_to_rgb(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    _stub_repo(monkeypatch, calls)
    model = InfinityModel(
        model_name="infinity",
        model_path=str(tmp_path / "infinity_2b_reg.pth"),
        repo_path=str(tmp_path),
        vae_path=str(tmp_path / "infinity_vae_d32reg.pth"),
        device="cpu",
    )

    request = Instance(arguments=("A red colored car.", str(tmp_path / "out.png"), "id-0"), metadata={"seed": 7})
    (image,) = model.generate([request])

    assert calls[0]["prompt"] == "A red colored car." and calls[0]["g_seed"] == request.seed
    assert image.mode == "RGB" and image.size == (4, 4)
    assert image.getpixel((0, 0)) == (255, 0, 0), "red from upstream (BGR) must be red in the saved image"
