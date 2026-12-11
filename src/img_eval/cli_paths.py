"""Run-bundle paths: the only place that turns a run config into the bundle's directories, and the files other
modules look for.

    <output root>/runs/<model_name>/<model_path tail>/<benchmark>/
        gen/                                  generated images (each records how it was made in its EXIF)
            generation_manifest.json          the settings the images were generated with
            refusals.jsonl                    the images the model's provider refused to make, if any
        eval/ (judge) or eval_<reward backend>/   summary.json, results.jsonl, run_manifest.json, ...
        model.json                            the model_path whose images gen/ holds
        run.log
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from img_eval.config import RunConfig

def _sanitize_token(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return sanitized or "unknown"


def model_path_variant_token(model_path: str | None) -> str:
    raw = str(model_path or "").strip()
    if not raw:
        return "unknown"

    trimmed = raw.rstrip("/\\")
    source = trimmed or raw
    tail = Path(source).name or source.split("/")[-1] or source
    return _sanitize_token(tail.lower())


def run_bundle_dir(run: RunConfig) -> Path:
    root = Path(run.output_dir).expanduser().resolve()
    return root / "runs" / run.model_name / model_path_variant_token(run.model_path) / run.benchmark


def generation_dir(run: RunConfig) -> Path:
    return run_bundle_dir(run) / "gen"


def generation_manifest_file(run: RunConfig) -> Path:
    """Written when images are generated: the settings they were made with (utils/run_manifest.py)."""
    return generation_dir(run) / "generation_manifest.json"


def refusals_file(run: RunConfig) -> Path:
    """One line per image of the last generation session that the model's provider refused to make."""
    return generation_dir(run) / "refusals.jsonl"


def evaluation_dir(run: RunConfig) -> Path:
    """``eval`` for an MLLM judge, ``eval_<backend>`` for a reward model (so several reward runs can coexist)."""
    if run.evaluator == "reward_model" and run.reward_model is not None:
        return run_bundle_dir(run) / f"eval_{run.reward_model.backend}"
    return run_bundle_dir(run) / "eval"


def evaluation_dirs(run: RunConfig) -> list[Path]:
    """The evaluation directories the bundle has by now: the judge's and each reward backend's."""
    bundle = run_bundle_dir(run)
    return sorted(path for path in (bundle / "eval", *bundle.glob("eval_*")) if path.is_dir())


def model_file(run: RunConfig) -> Path:
    """Records the full ``model_path``: the directory name keeps only its last segment, which models can share."""
    return run_bundle_dir(run) / "model.json"


def summary_file(run: RunConfig) -> Path:
    return evaluation_dir(run) / "summary.json"


def log_file(run: RunConfig) -> Path:
    return run_bundle_dir(run) / "run.log"
