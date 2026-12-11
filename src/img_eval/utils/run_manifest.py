"""Run manifests: what a bundle's images were generated with (``gen/``) and what an evaluation ran with."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from img_eval.cli_paths import (
    evaluation_dir,
    evaluation_dirs,
    generation_dir,
    generation_manifest_file,
    refusals_file,
)
from img_eval.config import RunConfig
from img_eval.utils.images import GenerationRecord
from img_eval.utils.io import dump_json, dump_jsonl
from img_eval.utils.logging import redact_url_credentials
from img_eval.version import __version__

_SECRET_KEYS = {
    "api_key",
    "access_token",
    "token",
    "secret",
    "password",
    "authorization",
}
_SECRET_SUFFIXES = ("_api_key", "_token", "_secret", "_password", "subscription_key")
# The libraries whose version can change the pixels of an image or a reward score.
_PACKAGES = ("torch", "diffusers", "transformers", "accelerate")
# What an evaluation leaves in its directory: the benchmark's results and summary, or debug_failure.json when
# they could not be written (benchmarks/), and the run manifest (below). The judge's reply log is not among them.
_EVALUATION_OUTPUTS = ("summary.json", "results.jsonl", "debug_failure.json", "run_manifest.json")


def _repo_root() -> Path | None:
    # Read Git metadata only from a source checkout; site-packages may live inside an unrelated repository.
    root = Path(__file__).resolve().parents[3]
    return root if (root / "pyproject.toml").is_file() else None


def _best_effort_git_sha() -> str | None:
    repo_root = _repo_root()
    if repo_root is None:
        return None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return None

    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha or None


def _redact_secrets(payload: Any) -> Any:
    if isinstance(payload, dict):
        redacted: dict[str, Any] = {}
        for key, value in payload.items():
            # HTTP header spellings too: "X-Api-Key" is checked as "x_api_key".
            name = str(key).lower().replace("-", "_")
            if name in _SECRET_KEYS or name.endswith(_SECRET_SUFFIXES):
                redacted[str(key)] = "<redacted>" if value is not None else None
            else:
                redacted[str(key)] = _redact_secrets(value)
        return redacted
    if isinstance(payload, list):
        return [_redact_secrets(item) for item in payload]
    if isinstance(payload, str):
        return redact_url_credentials(payload)  # a judge's base_url may carry a user name and password
    return payload


def _json_safe(value: Any) -> Any:
    """``value`` as plain JSON data: a YAML date or a non-finite float in an adapter setting becomes its text."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return str(value)


def _package_versions(names: Iterable[str]) -> dict[str, str | None]:
    """Installed versions, read from the package metadata (importing the packages is not needed)."""
    from importlib.metadata import PackageNotFoundError, version

    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _gpu_names() -> list[str]:
    """Model names of the CUDA devices this process sees, in torch's order; empty without CUDA."""
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        return [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    except Exception:
        return []


def _environment(extra_packages: Iterable[str] = ()) -> dict[str, Any]:
    """The software and hardware of this process: what results can depend on besides the settings."""
    return {
        "img_eval_version": __version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "packages": _package_versions((*_PACKAGES, *extra_packages)),
        "gpus": _gpu_names(),
    }


def _now() -> str:
    return datetime.now(UTC).isoformat()


@functools.cache
def _transport_settings(adapter: str) -> frozenset[str]:
    """The settings an adapter declares as transport-only: ``transport_settings`` on its class, none by default.

    An adapter that cannot be imported here declares none as far as this goes; building the model reports why.
    """
    from img_eval.inference.factory import resolve_adapter

    try:
        return frozenset(getattr(resolve_adapter(adapter), "transport_settings", ()))
    except Exception:
        return frozenset()


def generation_settings(cfg: RunConfig) -> dict[str, Any]:
    """The settings that decide which image a request should produce. Every image img_eval writes records their
    fingerprint.

    These are the weights (``model_path``), the adapter and everything the launch file passes to it (resolution,
    steps, guidance, dtype, LoRA, ...), and the file format (a lossy format changes the pixels). What belongs to
    one request is recorded per image next to the fingerprint: its inputs digest and its seed.

    Left out on purpose:

    - ``batch_size`` and ``num_gpu``. They decide which requests share a forward pass, which changes an image's
      pixels (GPU kernels round differently for other batch contents), but not which image a request should
      produce. A resumed run always batches differently from the run it continues (only the missing images are
      pending), so with them in the fingerprint no run could be resumed, on the same GPUs or on others. The
      generation manifest records them for each session instead.
    - ``overwrite_existing``, ``keep_refusals``, ``images_per_prompt``, ``dataset_limit``: they select the images
      to generate.
    - ``model_name`` (when ``adapter`` is set), the output directory and the launch file's path: names and places.
    - Library versions and GPU models: they can change pixels too, but an upgrade is not a setting of the run; they
      are recorded per session, and ``overwrite_existing: true`` regenerates after one.
    - Credentials: they are redacted first, so a rotated key keeps the images and the manifest can show exactly
      what was hashed.
    - The adapter's transport settings: how an API adapter carries its requests (timeout, retries, the delay
      between them, requests in flight) cannot change the image a request returns, so changing one must not make a
      resumed run ask, and pay, for every image again. The adapter names them; the manifest code does not know
      them. An endpoint (``base_url``) is not one of them: another endpoint can serve another model.
    """
    adapter = cfg.adapter or cfg.model_name
    transport = _transport_settings(adapter)
    return _redact_secrets(
        _json_safe(
            {
                "model_path": cfg.model_path.rstrip("/"),
                "adapter": adapter,
                "adapter_kwargs": {key: value for key, value in cfg.adapter_kwargs.items() if key not in transport},
                "output_format": cfg.output_format,
            }
        )
    )


def generation_fingerprint(cfg: RunConfig) -> str:
    """SHA-256 of ``generation_settings``; of the images that record settings, a resumed run reuses those with it."""
    canonical = json.dumps(generation_settings(cfg), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def generation_manifest_matches(record: Mapping[str, Any], cfg: RunConfig) -> bool:
    """Whether a generation manifest (or one of its sessions) is about this run's settings and seed."""
    return record.get("fingerprint") == generation_fingerprint(cfg) and record.get("seed") == cfg.seed


def load_generation_manifest(cfg: RunConfig) -> dict[str, Any] | None:
    """``gen/generation_manifest.json``, or None when the directory has none (or an unreadable one)."""
    try:
        manifest = json.loads(generation_manifest_file(cfg).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def record_refusal(cfg: RunConfig, image: str, reason: str, record: GenerationRecord) -> None:
    """Append a refused image (``<sample id>-<k>``, its file name without the extension) with the provider's reason
    and what the image would have recorded (``record``: the request's inputs, the settings, the seed), which tells a
    later run whether the refusal was of its request.

    Every rank appends its own; one short line per write keeps the ranks' lines apart.
    """
    refusal = {"image": image, "reason": reason[:1000], **dataclasses.asdict(record)}
    with refusals_file(cfg).open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(refusal, ensure_ascii=False) + "\n")


def load_refusals(cfg: RunConfig) -> list[dict[str, Any]]:
    """The refused images ``gen/refusals.jsonl`` lists, in the order they were recorded; empty without any.

    They are those of the last generation session, with the earlier refusals it kept (``keep_refusals``) first.
    """
    try:
        lines = refusals_file(cfg).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return [json.loads(line) for line in lines if line.strip()]


def _generation_sessions(manifest: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    sessions = (manifest or {}).get("sessions")
    return [session for session in sessions if isinstance(session, dict)] if isinstance(sessions, list) else []


def _write_generation_manifest(
    cfg: RunConfig, complete: bool, sessions: list[dict[str, Any]], unrecorded_images: int
) -> None:
    dump_json(
        generation_manifest_file(cfg),
        {
            # What the images of a complete manifest record as "settings" in their EXIF ImageDescription, except
            # the unrecorded ones.
            "fingerprint": generation_fingerprint(cfg),
            "settings": generation_settings(cfg),
            # Image k of a prompt records seed + k.
            "seed": cfg.seed,
            # False from the moment a session starts writing until every image of its plan is written: gen/ may
            # then hold images of these settings next to images of others.
            "complete": complete,
            # Images of the plan that were kept although they record no settings (made with another tool, for
            # example): nothing shows that they were generated with the settings above, and no session below wrote
            # them.
            "unrecorded_images": unrecorded_images,
            # Images of the last session's plan that do not exist because the model's provider refused to make them
            # (refusals.jsonl lists them with the provider's reason), in that session or, with keep_refusals, in an
            # earlier one. A complete manifest with refused images means: every image was asked for, and these are
            # missing.
            "refused_images": len(load_refusals(cfg)),
            "sessions": sessions,
        },
    )


def begin_generation_session(
    cfg: RunConfig,
    pending_images: int,
    total_images: int,
    num_gpu: int,
    unrecorded_images: int = 0,
    kept_refusals: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Record that this process group starts writing the ``pending_images`` of the plan's ``total_images`` images.

    Called before the first image is written. A session is one invocation that generated images; its ``batch_size``,
    ``num_gpu`` and the images that were pending decide which requests shared a forward pass.
    """
    sessions = _generation_sessions(load_generation_manifest(cfg))
    # The session asks for every missing image of the plan, those refused before among them, except the refusals it
    # was told to keep: the journal starts with these. Replaced in one step: the other ranks may be reading it.
    if kept_refusals:
        dump_jsonl(refusals_file(cfg), [dict(refusal) for refusal in kept_refusals])
    else:
        refusals_file(cfg).unlink(missing_ok=True)
    sessions.append(
        {
            "fingerprint": generation_fingerprint(cfg),
            "seed": cfg.seed,
            "started_at_utc": _now(),
            "completed_at_utc": None,
            "pending_images": pending_images,
            "total_images": total_images,
            "batch_size": cfg.batch_size,
            "num_gpu": num_gpu,
            "env": {**_environment(), "git_sha": _best_effort_git_sha()},
        }
    )
    _write_generation_manifest(cfg, complete=False, sessions=sessions, unrecorded_images=unrecorded_images)


def complete_generation(cfg: RunConfig, generated: bool, unrecorded_images: int) -> None:
    """Record that every image of the run's plan has been dealt with: written by the session that just ended
    (``generated``), found with this run's settings, kept without recorded settings (``unrecorded_images`` of them),
    or refused by the model's provider in that session (counted from ``refusals.jsonl``)."""
    manifest = load_generation_manifest(cfg)
    described = (
        manifest is not None
        and manifest.get("complete") is True
        and manifest.get("unrecorded_images", 0) == unrecorded_images
        and generation_manifest_matches(manifest, cfg)
    )
    if described and not generated:
        return  # nothing was written and nothing changed: the file stays as it is
    # Sessions of other settings (an earlier configuration, an attempt that failed) wrote none of the plan's images.
    sessions = [session for session in _generation_sessions(manifest) if generation_manifest_matches(session, cfg)]
    if generated and sessions:
        sessions[-1]["completed_at_utc"] = _now()
        if sessions[-1].get("pending_images") == sessions[-1].get("total_images"):
            sessions = sessions[-1:]  # it wrote every image of the plan, so the earlier sessions wrote none of them
    _write_generation_manifest(cfg, complete=True, sessions=sessions, unrecorded_images=unrecorded_images)


def _model_section(cfg: RunConfig, generation: Mapping[str, Any] | None) -> dict[str, Any]:
    """How the scored images were generated, from the manifest written with them (``generation``).

    The launch file only supplies what selects images (``images_per_prompt``, ``dataset_limit``) and names the run.
    Without a generation manifest the launch file's settings are listed, and nothing ties them to the images; the
    same holds for the ``unrecorded_images`` a generation manifest counts.
    """
    settings = generation.get("settings") if generation is not None else None
    if not isinstance(settings, Mapping):
        settings = generation_settings(cfg)
    sessions = _generation_sessions(generation)
    last_session = sessions[-1] if sessions else {}
    return {
        "model_name": cfg.model_name,
        "model_path": settings.get("model_path"),
        "adapter": settings.get("adapter"),
        "output_format": settings.get("output_format"),
        # The adapter settings as the generation manifest lists them, under the name they have there.
        "adapter_kwargs": dict(settings.get("adapter_kwargs") or {}),
        # Of the last session that wrote images; a resumed bundle has several (see "generation").
        "batch_size": last_session.get("batch_size") if generation is not None else cfg.batch_size,
        "num_gpu": last_session.get("num_gpu"),
        "overwrite_existing": cfg.overwrite_existing,
        "images_per_prompt": cfg.images_per_prompt,
        "seed": generation.get("seed") if generation is not None else cfg.seed,
        "dataset_limit": cfg.dataset_limit,
    }


def _uses_local_vllm(cfg: RunConfig) -> bool:
    if cfg.evaluator == "mllm_as_judge" and cfg.mllm_as_judge is not None:
        return cfg.mllm_as_judge.backend == "local"
    reward = cfg.reward_model
    return cfg.evaluator == "reward_model" and reward is not None and reward.openai is not None and (
        reward.openai.backend == "local"
    )


def _dataset_section(cfg: RunConfig) -> dict[str, Any] | None:
    """The dataset the benchmark loads, and the revision it is pinned to (a full commit hash is checked on load).

    None for a benchmark that has no ``benchmark.yaml`` (a benchmark object built in code).
    """
    from img_eval.benchmarks.manager import get_benchmark_spec

    try:
        dataset = get_benchmark_spec(cfg.benchmark).dataset
    except ValueError:
        return None
    return {
        "path": dataset.path,
        "name": dataset.name,
        "split": dataset.split,
        "revision": dataset.kwargs.get("revision"),
    }


def _stable_payload(cfg: RunConfig, generation: Mapping[str, Any] | None, num_processes: int) -> dict[str, Any]:
    return {
        # Adapter settings can carry credentials (an API key, a Hub token in pipeline_load_kwargs, auth headers).
        "model": _redact_secrets(_model_section(cfg, generation)),
        "benchmark": {
            "benchmark": cfg.benchmark,
            "dataset": _dataset_section(cfg),
            "benchmark_args": _redact_secrets(cfg.benchmark_args),
            "eval_random_sample": cfg.eval_random_sample,
            # Seeds eval_random_sample and the hooks' random draws (benchmarks/base.py).
            "random_seed": int(os.environ.get("IMG_EVAL_RANDOM_SEED", "0")),
            "evaluator": cfg.evaluator,
            "mllm_as_judge": (
                _redact_secrets(cfg.mllm_as_judge.model_dump(mode="python")) if cfg.mllm_as_judge is not None else None
            ),
            "reward_model": (
                _redact_secrets(cfg.reward_model.model_dump(mode="python")) if cfg.reward_model is not None else None
            ),
        },
        "paths": {
            "dataset_cache_dir": cfg.dataset_dir,
            "generation_output_dir": str(generation_dir(cfg)),
            "evaluation_output_dir": str(evaluation_dir(cfg)),
        },
        "config_sources": {
            "model_config_path": cfg.launch_path,
            "benchmark_config_path": f"code://{cfg.benchmark}",
        },
        # Of the evaluating process; each generation session records its own under "generation".
        "env": {
            # A local judge or reward server runs vLLM from this environment.
            **_environment(extra_packages=("vllm",) if _uses_local_vllm(cfg) else ()),
            # More than 1 only for a reward model that scored on several GPUs through Accelerate.
            "num_processes": num_processes,
        },
        "git": {
            "sha": _best_effort_git_sha(),
        },
    }


def build_run_manifest(
    cfg: RunConfig, generation: Mapping[str, Any] | None = None, num_processes: int = 1
) -> dict[str, Any]:
    """Build the evaluation's run manifest with a deterministic fingerprint.

    ``generation`` is the bundle's generation manifest (``load_generation_manifest``): the ``model`` section is
    taken from it and it is copied under ``generation``, so the manifest describes the settings the scored images
    were made with, whatever the launch file says by now.
    """
    stable_payload = _stable_payload(cfg, generation, num_processes)
    canonical = json.dumps(stable_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    manifest = dict(stable_payload)
    manifest["fingerprint"] = fingerprint
    # Not part of the fingerprint: it holds the sessions' timestamps.
    manifest["generation"] = dict(generation) if generation is not None else None
    manifest["generated_at_utc"] = _now()
    return manifest


def _discard_outputs(directory: Path) -> bool:
    """Remove an evaluation's outputs from ``directory``, and the directory if that leaves it empty. The judge's
    reply log stays: ``overwrite_responses: false`` reuses a reply only for the very same request, images included.
    Returns whether the directory held any."""
    outputs = [directory / name for name in _EVALUATION_OUTPUTS if (directory / name).is_file()]
    for output in outputs:
        output.unlink(missing_ok=True)
    if outputs and not any(directory.iterdir()):
        directory.rmdir()
    return bool(outputs)


def discard_previous_evaluation(cfg: RunConfig) -> bool:
    """An evaluation starts: remove the previous results of its directory, which from here on shows this
    evaluation's results or none. One that fails or is interrupted must not leave an earlier one's summary behind.
    Returns whether there were any."""
    return _discard_outputs(evaluation_dir(cfg))


def _scored_images_of_these_settings(directory: Path, cfg: RunConfig) -> bool:
    """Whether the results in ``directory`` were made from images of this run's generation settings.

    Their run manifest holds the generation manifest as it was when they were made. They are of these settings
    when it names this run's fingerprint and seed and counts no image without recorded settings: of such an image
    nothing shows what it was made with, and the fingerprint next to it is only the launch file's of that day.
    """
    try:
        generation = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))["generation"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return (
        isinstance(generation, Mapping)
        and generation_manifest_matches(generation, cfg)
        and not generation.get("unrecorded_images")
    )


def discard_evaluations_of_other_settings(cfg: RunConfig) -> list[Path]:
    """A generation session begins: remove the results that were not made from images of this run's settings.

    From here on ``gen/`` holds images of this run's settings, and until the session ends they can stand next to
    the images it held. Results of images made with these very settings stay, whichever evaluator gave them and
    also when the session draws the images again: they are a true record of images made with these settings, and
    their run manifest names the sessions that drew the ones they scored. The results of every other evaluation
    (other settings or another seed, images without recorded settings, or no run manifest to tell) would describe
    images that are no longer the ones in ``gen/``, so they go before the first image is written. Returns the
    directories whose results were removed.
    """
    return [
        directory
        for directory in evaluation_dirs(cfg)
        if not _scored_images_of_these_settings(directory, cfg) and _discard_outputs(directory)
    ]


def discard_evaluations(cfg: RunConfig) -> list[Path]:
    """Remove the results of every evaluation of the bundle: a generation session replaces images they scored.

    The settings do not tell this case apart (see ``discard_evaluations_of_other_settings``): the images are of
    the run's settings before and after, but a request the benchmark now gives differs from the one an existing
    image was made from, so the image a result scored is replaced by one of another prompt or input. Returns the
    directories whose results were removed.
    """
    return [directory for directory in evaluation_dirs(cfg) if _discard_outputs(directory)]


def has_evaluation_results(cfg: RunConfig) -> bool:
    """Whether any evaluation directory of the bundle holds results."""
    return any((directory / name).is_file() for directory in evaluation_dirs(cfg) for name in _EVALUATION_OUTPUTS)


def write_run_manifest(
    cfg: RunConfig, output_dir: Path, generation: Mapping[str, Any] | None, num_processes: int
) -> None:
    """Write run manifest JSON to output directory."""
    manifest = build_run_manifest(cfg, generation=generation, num_processes=num_processes)
    dump_json(output_dir / "run_manifest.json", manifest)
