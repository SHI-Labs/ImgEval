"""Opt-in end-to-end run with real weights: FLUX.2-klein-4B generates one WISE image and the local vLLM judge of
`configs/eval/judge_local.yaml` scores it.

Needs the full install, a GPU, and network access for the FLUX.2-klein-4B weights, the judge's weights and the WISE
dataset:
    IMG_EVAL_RUN_REAL_E2E=1 pytest -m real_e2e
Skipped when the variable is unset (CI).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from img_eval.cli_paths import model_path_variant_token
from tests.golden_support import CONFIG_ROOT, REPO_ROOT


@pytest.mark.real_e2e
def test_e2e_flux_wise_real_opt_in(tmp_path: Path) -> None:
    if os.getenv("IMG_EVAL_RUN_REAL_E2E") != "1":
        pytest.skip("Set IMG_EVAL_RUN_REAL_E2E=1 to run real model end-to-end test")

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{env.get('PYTHONPATH', '')}"
    env.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")

    config_root = tmp_path / "configs"
    models_dir = config_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    output_dir = tmp_path / "outputs"
    dataset_cache_root = tmp_path / "datasets"

    model_cfg = models_dir / "flux.yaml"
    model_cfg.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "  width: 1024",
                "  height: 1024",
                "  num_inference_steps: 4",
                "  guidance_scale: 1",
                "  output_format: png",
                "  images_per_prompt: 1",
                "general:",
                "  num_gpu: 1",
                f"  output_dir: {output_dir}",
                f"  dataset_dir: {dataset_cache_root}",
                "evaluation:",
                "  benchmark: wise",
                "  benchmark_args:",
                "    categories:",
                "      - culture",
                "  dataset_limit: 1",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                f"      config_path: {CONFIG_ROOT / 'eval' / 'judge_local.yaml'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    command = [
        sys.executable,
        "-m",
        "img_eval.cli",
        str(model_cfg),
    ]
    proc = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    model_variant = model_path_variant_token("black-forest-labs/FLUX.2-klein-4B")
    run_dir = output_dir / "runs" / "flux" / model_variant / "wise"
    assert run_dir.exists()

    summary_path = run_dir / "eval" / "summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "overall_score" in summary
    assert summary["num_evaluated"] >= 1

    gen_dir = run_dir / "gen"
    assert gen_dir.exists()
    assert len(list(gen_dir.glob("**/*.png"))) >= 1

    log_path = run_dir / "run.log"
    assert log_path.exists()
