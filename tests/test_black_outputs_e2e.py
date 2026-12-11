"""A run logs a warning when a model returns all-black images.

Detects completely black outputs caused by numerical issues (such as NaNs in vision encoders) or safety checker
suppression, alerting users before benchmarks score blank images.
"""

from __future__ import annotations

import os
from pathlib import Path

from tests.golden_support import run_cli

_BLACK_MODEL = '''
from PIL import Image

from img_eval.inference.base import BaseImageModel


class BlackModel(BaseImageModel):
    def __init__(self, model_name, model_path, **kwargs):
        super().__init__(model_name, model_path)

    def generate(self, requests):
        return [Image.new("RGB", (8, 8), (0, 0, 0) if "cat" in r.prompt else (40, 40, 40)) for r in requests]
'''


def test_a_run_whose_model_returned_black_images_says_so(tmp_path: Path) -> None:
    (tmp_path / "black_model.py").write_text(_BLACK_MODEL, encoding="utf-8")
    launch = tmp_path / "launch.yaml"
    launch.write_text(
        "generation:\n  model_name: black_model:BlackModel\n  model_path: none\n  batch_size: 2\n"
        "  images_per_prompt: 1\ngeneral:\n  num_gpu: 1\n  skip_evaluation: true\n"
        f"  output_dir: {tmp_path / 'out'}\n  dataset_dir: {tmp_path / 'datasets'}\n"
        "evaluation:\n  benchmark: golden_t2i\n  dataset_limit: -1\n",
        encoding="utf-8",
    )
    proc = run_cli(launch, {"PYTHONPATH": os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")]))})

    images = sorted((tmp_path / "out").rglob("gen/*.png"))
    assert len(images) == 4
    assert "[GENERATION] 1 of 4 images written are entirely black (doc-000001-0.png)" in proc.stderr
