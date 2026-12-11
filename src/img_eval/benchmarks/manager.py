"""Discover benchmarks from ``benchmark.yaml`` and ``utils.py``.

Hooks use ``!function`` references; custom benchmarks need only these files.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import logging
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

logger = logging.getLogger(__name__)

UserCallable = Callable[..., Any]


@dataclass(frozen=True)
class HFDatasetConfig:
    """HuggingFace dataset source definition for one benchmark."""

    path: str
    split: str
    name: str | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)
    preserve_media_columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class BenchmarkTaskSpec:
    """Fully-resolved benchmark task specification loaded from YAML."""

    name: str
    yaml_path: Path
    dataset: HFDatasetConfig
    benchmark_args: dict[str, Any]
    process_request: UserCallable | None = None
    process_results: UserCallable | None = None
    aggregate_results: UserCallable | None = None
    # "t2i" or "image_edit". Descriptive: no code reads it; a plan turn with images is an edit request.
    task_type: str = "t2i"
    reward_group_by: tuple[str, ...] = ()
    # Reward overall_score averages group scores, not all docs (reward_group_by).
    reward_overall_by: str | None = None
    # With a judge: how many images per prompt process_results scores (None: as many as it is given).
    judge_images_per_prompt: int | None = None
    # Judge parse retries per doc; the judge profile can override this benchmark default.
    judge_parse_retry_max_rounds: int = 0
    doc_to_generation_plan: UserCallable | None = None
    # Optional: False for a document that is generated but, by design, not judged (it is outside coverage).
    doc_is_judged: UserCallable | None = None


def _normalize_benchmark_name(token: str) -> str:
    sanitized = re.sub(r"[^0-9A-Za-z_.-]+", "_", token.strip())
    return sanitized or "unknown"


def _builtin_task_root() -> Path:
    return Path(__file__).resolve().parent


def _candidate_task_roots() -> list[Path]:
    roots: list[Path] = [_builtin_task_root()]
    extra = os.environ.get("IMG_EVAL_BENCHMARK_PATHS", "")
    for raw in extra.split(os.pathsep):
        token = raw.strip()
        if not token:
            continue
        path = Path(token).expanduser().resolve()
        if not path.is_dir():
            logger.warning(
                "Skipping IMG_EVAL_BENCHMARK_PATHS entry (not a directory): %s", path,
            )
            continue
        logger.info("Adding external benchmark root from IMG_EVAL_BENCHMARK_PATHS: %s", path)
        roots.append(path)
    return roots


class _SimpleLoader(yaml.SafeLoader):
    pass


def _ignore_function_constructor(loader: _SimpleLoader, node: yaml.Node) -> str:
    if isinstance(node, yaml.ScalarNode):
        return node.value
    return ""


_SimpleLoader.add_constructor("!function", _ignore_function_constructor)


_INDEX_BY_NAME: dict[str, Path] = {}
_INDEX_READY = False
_MODULE_CACHE: dict[Path, ModuleType] = {}


def _load_yaml_simple(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fp:
        data = yaml.load(fp, Loader=_SimpleLoader)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Benchmark YAML must be a mapping: {path}")
    return data


def _load_module_from_file(module_path: Path) -> ModuleType:
    cached = _MODULE_CACHE.get(module_path)
    if cached is not None:
        return cached

    logger.info("Loading benchmark utils module: %s", module_path)
    # Stable across processes (hash() of a str is salted per process), readable in tracebacks.
    digest = hashlib.sha1(str(module_path).encode("utf-8")).hexdigest()[:8]
    stem = _normalize_benchmark_name(f"{module_path.parent.name}_{module_path.stem}")
    module_name = f"img_eval.user_benchmarks.{stem}_{digest}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load Python module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    # Registered before it runs, as an import would: @dataclass and typing look the module up by name.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    _MODULE_CACHE[module_path] = module
    return module


def _import_function_from_ref(ref: str, yaml_path: Path) -> UserCallable:
    parts = ref.split(".")
    if len(parts) < 2:
        raise ValueError(f"Invalid !function reference '{ref}' in {yaml_path}. Expected '<module>.<function>'.")

    *module_parts, function_name = parts
    module_name = ".".join(module_parts)
    relative_module_path = yaml_path.parent / f"{module_name.replace('.', os.sep)}.py"
    # Block path traversal: resolved module must stay under the YAML's own directory.
    yaml_dir = yaml_path.parent.resolve()
    if not relative_module_path.resolve().is_relative_to(yaml_dir):
        raise ValueError(
            f"!function reference '{ref}' in {yaml_path} resolves outside the benchmark "
            f"directory ({yaml_dir})."
        )

    if relative_module_path.exists():
        module = _load_module_from_file(relative_module_path.resolve())
    else:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            raise ImportError(
                f"Failed to import function '{ref}' from benchmark YAML {yaml_path}. "
                f"Tried relative module '{relative_module_path}' and absolute import '{module_name}'."
            ) from exc

    try:
        fn = getattr(module, function_name)
    except AttributeError as exc:
        raise ImportError(
            f"Function '{function_name}' not found in module '{module.__name__}' for benchmark YAML {yaml_path}."
        ) from exc

    if not callable(fn):
        raise TypeError(f"Referenced symbol '{ref}' in benchmark YAML {yaml_path} is not callable.")
    return fn


def _build_function_loader(yaml_path: Path) -> type[yaml.SafeLoader]:
    class _FunctionLoader(yaml.SafeLoader):
        pass

    def _function_constructor(loader: yaml.SafeLoader, node: yaml.Node) -> UserCallable:
        if not isinstance(node, yaml.ScalarNode):
            raise TypeError(f"!function in {yaml_path} must be a scalar node")
        ref = node.value
        return _import_function_from_ref(ref=ref, yaml_path=yaml_path)

    _FunctionLoader.add_constructor("!function", _function_constructor)
    return _FunctionLoader


def _load_yaml_full(path: Path) -> dict[str, Any]:
    loader_cls = _build_function_loader(path)
    with open(path, encoding="utf-8") as fp:
        data = yaml.load(fp, Loader=loader_cls)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Benchmark YAML must be a mapping: {path}")
    return data


def _resolve_dataset_path_like(value: Any, yaml_path: Path) -> Any:
    if isinstance(value, str):
        candidate = (yaml_path.parent / value).resolve()
        if candidate.exists():
            return str(candidate)
        return value

    if isinstance(value, list):
        return [_resolve_dataset_path_like(item, yaml_path=yaml_path) for item in value]

    if isinstance(value, dict):
        return {str(key): _resolve_dataset_path_like(item, yaml_path=yaml_path) for key, item in value.items()}

    return value


_LOCAL_DATA_BUILDERS = {".jsonl": "json", ".json": "json", ".csv": "csv", ".parquet": "parquet"}
# Files written by `Dataset.save_to_disk` / `DatasetDict.save_to_disk`.
_SAVE_TO_DISK_MARKERS = ("state.json", "dataset_dict.json")


def _local_dataset_source(path_value: str, yaml_path: Path) -> tuple[str, dict[str, Any]] | None:
    """Map local dataset paths to ``datasets`` arguments; return None for Hub IDs and builders.

    Resolve relative paths from ``benchmark.yaml``. Data files use an inferred builder;
    saved datasets use ``load_from_disk``.
    """
    candidate = Path(path_value).expanduser()
    if not candidate.is_absolute():
        candidate = yaml_path.parent / candidate
    candidate = candidate.resolve()

    if candidate.is_file():
        builder = _LOCAL_DATA_BUILDERS.get(candidate.suffix.lower())
        if builder is None:
            supported = ", ".join(sorted(_LOCAL_DATA_BUILDERS))
            raise ValueError(
                f"dataset.path {path_value!r} in {yaml_path} is a {candidate.suffix or 'extension-less'} file; "
                f"local data files must be one of: {supported}."
            )
        return builder, {"data_files": str(candidate)}
    if candidate.is_dir():
        if any((candidate / marker).is_file() for marker in _SAVE_TO_DISK_MARKERS):
            return str(candidate), {"load_from_disk": True}
        return str(candidate), {}

    if path_value.startswith((".", "/", "~")) or Path(path_value).suffix.lower() in _LOCAL_DATA_BUILDERS:
        raise ValueError(
            f"dataset.path {path_value!r} in {yaml_path} looks like a local file or directory, but {candidate} "
            "does not exist. Relative paths are resolved from the benchmark.yaml directory."
        )
    return None


def _dataset_from_yaml(raw: dict[str, Any], yaml_path: Path) -> HFDatasetConfig:
    dataset_block = raw.get("dataset")
    if dataset_block is None:
        raise ValueError(f"Benchmark YAML {yaml_path} must define dataset block")

    if not isinstance(dataset_block, dict):
        raise ValueError(f"Invalid dataset block in {yaml_path}: expected mapping")

    dataset_path = dataset_block.get("path")
    if not dataset_path:
        raise ValueError(f"Invalid dataset block in {yaml_path}: 'path' is required")
    dataset_path = str(dataset_path).strip()

    kwargs = dataset_block.get("kwargs", {})
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, dict):
        raise ValueError(f"Invalid dataset.kwargs in {yaml_path}: expected mapping")
    kwargs = _resolve_dataset_path_like(kwargs, yaml_path=yaml_path)
    revision = kwargs.get("revision")
    if revision is not None and not isinstance(revision, str):
        # An unquoted revision of digits only is a number to YAML, and the number is not the revision written.
        raise ValueError(
            f"Invalid dataset.kwargs.revision in {yaml_path}: YAML reads the value as the "
            f"{type(revision).__name__} {revision!r}, not as text. Write the revision in quotes."
        )

    local_source = _local_dataset_source(dataset_path, yaml_path=yaml_path)
    if local_source is not None:
        dataset_path, local_kwargs = local_source
        clashing = sorted(set(local_kwargs) & set(kwargs))
        if clashing:
            raise ValueError(
                f"dataset.path in {yaml_path} points at local data, so dataset.kwargs must not also set {clashing}."
            )
        kwargs = {**kwargs, **local_kwargs}

    # Local files load as a single "train" split, so the split may be omitted for them.
    split = dataset_block.get("split") or ("train" if local_source is not None else None)
    if not split:
        raise ValueError(f"Invalid dataset block in {yaml_path}: 'split' is required for hub datasets")

    preserve_media_columns_raw = dataset_block.get("preserve_media_columns", ())
    if preserve_media_columns_raw is None:
        preserve_media_columns_raw = ()
    if not isinstance(preserve_media_columns_raw, list | tuple):
        raise ValueError(f"Invalid dataset.preserve_media_columns in {yaml_path}: expected list[str]")

    preserve_media_columns: list[str] = []
    for item in preserve_media_columns_raw:
        token = str(item).strip()
        if token:
            preserve_media_columns.append(token)

    return HFDatasetConfig(
        path=str(dataset_path),
        name=None if dataset_block.get("name") is None else str(dataset_block.get("name")),
        split=str(split),
        kwargs=dict(kwargs),
        preserve_media_columns=tuple(preserve_media_columns),
    )


def _extract_benchmark_args(raw: dict[str, Any]) -> dict[str, Any]:
    args = raw.get("benchmark_args", {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ValueError("benchmark YAML field 'benchmark_args' must be a mapping")
    return dict(args)


def _index_benchmark_specs() -> None:
    global _INDEX_READY
    if _INDEX_READY:
        return

    indexed: dict[str, Path] = {}
    for root in _candidate_task_roots():
        for yaml_path in sorted(root.glob("**/benchmark.yaml")):
            payload = _load_yaml_simple(yaml_path)
            benchmark_name = payload.get("benchmark")
            if not isinstance(benchmark_name, str) or not benchmark_name.strip():
                raise ValueError(f"Benchmark YAML must define non-empty 'benchmark': {yaml_path}")

            benchmark_name = benchmark_name.strip()
            if benchmark_name in indexed:
                continue
            indexed[benchmark_name] = yaml_path.resolve()

    _INDEX_BY_NAME.clear()
    _INDEX_BY_NAME.update(indexed)
    _INDEX_READY = True


def list_benchmarks() -> list[str]:
    """List all discovered config-driven benchmark names."""
    _index_benchmark_specs()
    return sorted(_INDEX_BY_NAME)


def _get_yaml_path(name: str) -> Path:
    _index_benchmark_specs()
    try:
        return _INDEX_BY_NAME[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported benchmark={name!r}. Available: {sorted(_INDEX_BY_NAME)}") from exc


def _load_spec(benchmark_name: str) -> BenchmarkTaskSpec:
    yaml_path = _get_yaml_path(benchmark_name)  # the file whose `benchmark:` is this name (_index_benchmark_specs)
    raw = _load_yaml_full(yaml_path)

    if raw.get("doc_to_prompt") is not None or raw.get("doc_to_image") is not None:
        raise ValueError(
            f"Benchmark '{benchmark_name}' in {yaml_path} declares 'doc_to_prompt'/'doc_to_image', which img_eval "
            "does not use: declare 'doc_to_generation_plan' instead (see docs/benchmarks.md)."
        )

    doc_to_generation_plan = raw.get("doc_to_generation_plan")
    if not callable(doc_to_generation_plan):
        raise ValueError(
            f"Benchmark '{benchmark_name}' in {yaml_path} must define callable doc_to_generation_plan"
        )

    process_request = raw.get("process_request")
    if process_request is not None and not callable(process_request):
        raise ValueError(f"Benchmark '{benchmark_name}' in {yaml_path} must define callable process_request")

    process_results = raw.get("process_results")
    if process_results is not None and not callable(process_results):
        raise ValueError(f"Benchmark '{benchmark_name}' in {yaml_path} must define callable process_results")

    aggregate_results = raw.get("aggregate_results")
    if aggregate_results is not None and not callable(aggregate_results):
        raise ValueError(f"Benchmark '{benchmark_name}' in {yaml_path} must define callable aggregate_results")

    doc_is_judged = raw.get("doc_is_judged")
    if doc_is_judged is not None and not callable(doc_is_judged):
        raise ValueError(f"Benchmark '{benchmark_name}' in {yaml_path} must define callable doc_is_judged")

    dataset_cfg = _dataset_from_yaml(raw, yaml_path=yaml_path)

    task_type = str(raw.get("task_type", "t2i")).strip()
    if task_type not in ("t2i", "image_edit"):
        raise ValueError(
            f"Benchmark '{benchmark_name}' in {yaml_path} has invalid task_type={task_type!r}. "
            "Must be 't2i' or 'image_edit'."
        )

    reward_group_by_raw = raw.get("reward_group_by", [])
    if reward_group_by_raw is None:
        reward_group_by_raw = []
    if not isinstance(reward_group_by_raw, list):
        raise ValueError(
            f"Benchmark '{benchmark_name}' in {yaml_path} has invalid reward_group_by: expected list of strings."
        )
    reward_group_by = tuple(str(item).strip() for item in reward_group_by_raw if str(item).strip())
    reward_overall_by = raw.get("reward_overall_by")
    if reward_overall_by is not None and reward_overall_by not in reward_group_by:
        raise ValueError(
            f"Benchmark '{benchmark_name}' in {yaml_path} has reward_overall_by={reward_overall_by!r}, "
            f"which must be one of reward_group_by {list(reward_group_by)}."
        )
    judge_images_per_prompt = raw.get("judge_images_per_prompt")
    if judge_images_per_prompt is not None and (
        not isinstance(judge_images_per_prompt, int) or isinstance(judge_images_per_prompt, bool)
        or judge_images_per_prompt < 1
    ):
        raise ValueError(
            f"Benchmark '{benchmark_name}' in {yaml_path} has judge_images_per_prompt={judge_images_per_prompt!r}; "
            "expected a positive integer."
        )
    judge_parse_retry_max_rounds = raw.get("judge_parse_retry_max_rounds")
    if judge_parse_retry_max_rounds is None:
        judge_parse_retry_max_rounds = 0
    if (
        not isinstance(judge_parse_retry_max_rounds, int) or isinstance(judge_parse_retry_max_rounds, bool)
        or judge_parse_retry_max_rounds < 0
    ):
        raise ValueError(
            f"Benchmark '{benchmark_name}' in {yaml_path} has "
            f"judge_parse_retry_max_rounds={judge_parse_retry_max_rounds!r}; expected a non-negative integer."
        )

    return BenchmarkTaskSpec(
        name=benchmark_name,
        yaml_path=yaml_path,
        dataset=dataset_cfg,
        doc_to_generation_plan=doc_to_generation_plan,
        doc_is_judged=doc_is_judged,
        process_request=process_request,
        process_results=process_results,
        aggregate_results=aggregate_results,
        benchmark_args=_extract_benchmark_args(raw),
        task_type=task_type,
        reward_group_by=reward_group_by,
        reward_overall_by=reward_overall_by,
        judge_images_per_prompt=judge_images_per_prompt,
        judge_parse_retry_max_rounds=judge_parse_retry_max_rounds,
    )


_SPEC_CACHE: dict[str, BenchmarkTaskSpec] = {}


def get_benchmark_spec(name: str) -> BenchmarkTaskSpec:
    """Load and cache one benchmark task specification."""
    cached = _SPEC_CACHE.get(name)
    if cached is not None:
        return cached

    spec = _load_spec(name)
    _SPEC_CACHE[name] = spec
    return spec


def normalize_benchmark_args(benchmark: str, benchmark_args: dict[str, Any]) -> dict[str, Any]:
    """Validate a benchmark_args mapping for ``benchmark`` (which must exist) and return a copy."""
    get_benchmark_spec(benchmark)
    if not isinstance(benchmark_args, dict):
        raise ValueError(
            f"Invalid benchmark_args for benchmark '{benchmark}': expected mapping, "
            f"got {type(benchmark_args).__name__}."
        )
    normalized = dict(benchmark_args)
    forbidden = sorted({"sample_size", "sample_seed"}.intersection(normalized))
    if forbidden:
        raise ValueError(
            f"benchmark_args for benchmark '{benchmark}' cannot set {forbidden}. "
            "Use evaluation.dataset_limit (-1=full dataset, >0=first N items in dataset order)."
        )
    return normalized


def get_benchmark_defaults(name: str) -> dict[str, Any]:
    """Return benchmark-level config defaults from task YAML."""
    args = get_benchmark_spec(name).benchmark_args
    if not args:
        return {}
    return {"benchmark_args": dict(args)}
