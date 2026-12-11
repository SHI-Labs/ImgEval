"""Configuration models and loading utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from img_eval.utils.io import load_yaml

EvaluatorType = Literal["mllm_as_judge", "reward_model"]
OutputFormat = Literal["png", "jpeg", "webp"]
RewardInferenceBackend = Literal["accelerate", "openai"]


class VLLMJudgeRuntimeConfig(BaseModel):
    """vLLM runtime configuration for OpenAI-compatible benchmark judging."""

    model_config = ConfigDict(extra="forbid")

    serve_config: dict[str, Any] = Field(default_factory=dict)
    startup_timeout_s: int = Field(default=600, ge=1)
    startup_poll_interval_s: float = Field(default=1.0, gt=0.0)


class MLLMJudgeAPIConfig(BaseModel):
    """Shared OpenAI-compatible transport/runtime config for MLLM judging."""

    model_config = ConfigDict(extra="forbid")

    model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    base_url: str | None = None
    api_key: str | None = None
    max_retries: int = Field(default=3, ge=1)
    request_timeout: int = Field(default=300, ge=1)
    batch_size: int = Field(default=32, ge=1)
    extra_body: dict[str, Any] | None = Field(default=None)


class JudgeConfig(BaseModel):
    """MLLM-as-judge runtime settings."""

    model_config = ConfigDict(extra="forbid")

    _source_path: str | None = PrivateAttr(default=None)

    backend: Literal["local", "remote"] = "local"
    api: MLLMJudgeAPIConfig = Field(default_factory=MLLMJudgeAPIConfig)
    api_pool: list[MLLMJudgeAPIConfig] = Field(default_factory=list)
    vllm: VLLMJudgeRuntimeConfig = Field(default_factory=VLLMJudgeRuntimeConfig)
    # None: each benchmark's judge_parse_retry_max_rounds (benchmark.yaml); a number applies to every benchmark.
    parse_retry_max_rounds: int | None = Field(default=None, ge=0)
    # Images go to the judge as JPEG at this quality (a 1024x1024 PNG is ~8x larger). None sends each image file's
    # own bytes, as the official evaluation scripts do.
    image_jpeg_quality: int | None = Field(default=90, ge=1, le=100)

    def remote_api_configs(self) -> list[MLLMJudgeAPIConfig]:
        if self.api_pool:
            return list(self.api_pool)
        return [self.api]

    @model_validator(mode="after")
    def validate_backend_requirements(self) -> JudgeConfig:
        """Validate backend-specific requirements for unified OpenAI client settings."""
        if self.backend == "local":
            if self.api_pool:
                raise ValueError("mllm_as_judge.api_pool is only valid when backend='remote'")

            serve_config = self.vllm.serve_config
            if not isinstance(serve_config, dict) or not serve_config:
                raise ValueError("mllm_as_judge.vllm.serve_config must be set when backend='local'")

            serve_model = serve_config.get("model")
            if not isinstance(serve_model, str) or not serve_model.strip():
                raise ValueError("mllm_as_judge.vllm.serve_config.model must be set when backend='local'")
            self.api.model = serve_model.strip()

        if self.backend == "remote":
            remote_apis = self.remote_api_configs()
            for index, api_cfg in enumerate(remote_apis):
                base_url = api_cfg.base_url
                if isinstance(base_url, str) and base_url.strip():
                    continue

                if self.api_pool:
                    raise ValueError(f"mllm_as_judge.api_pool[{index}].base_url must be set when backend='remote'")
                raise ValueError("mllm_as_judge.api.base_url must be set when backend='remote'")
        return self


class RewardOpenAIConfig(BaseModel):
    """OpenAI-compatible runtime settings for reward-model inference."""

    model_config = ConfigDict(extra="forbid")

    _source_path: str | None = PrivateAttr(default=None)

    backend: Literal["local", "remote"] = "local"
    api: MLLMJudgeAPIConfig = Field(default_factory=MLLMJudgeAPIConfig)
    vllm: VLLMJudgeRuntimeConfig = Field(default_factory=VLLMJudgeRuntimeConfig)
    # As JudgeConfig.image_jpeg_quality: JPEG at this quality, None for each image file's own bytes.
    image_jpeg_quality: int | None = Field(default=90, ge=1, le=100)

    @model_validator(mode="after")
    def validate_backend_requirements(self) -> RewardOpenAIConfig:
        """Validate backend-specific requirements for reward OpenAI transport."""
        if self.backend == "local":
            serve_config = self.vllm.serve_config
            if not isinstance(serve_config, dict) or not serve_config:
                raise ValueError("reward_model.openai.vllm.serve_config must be set when backend='local'")

            serve_model = serve_config.get("model")
            if not isinstance(serve_model, str) or not serve_model.strip():
                raise ValueError("reward_model.openai.vllm.serve_config.model must be set when backend='local'")
            self.api.model = serve_model.strip()

        if self.backend == "remote":
            base_url = self.api.base_url
            if not isinstance(base_url, str) or not base_url.strip():
                raise ValueError("reward_model.openai.api.base_url must be set when backend='remote'")
        return self


class RewardConfig(BaseModel):
    """Reward-model runtime settings for benchmark evaluation."""

    model_config = ConfigDict(extra="forbid")

    backend: str = "pickscore"
    inference_backend: RewardInferenceBackend
    openai: RewardOpenAIConfig | None = None
    device: str = "auto"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    batch_size: int = Field(default=8, ge=1)
    download_root: str | None = None
    accelerate_mixed_precision: Literal["no", "fp16", "bf16"] = "no"
    backend_kwargs: dict[str, Any] = Field(default_factory=dict)
    # Retry scoreless replies this many rounds; unresolved requests stay unscored.
    parse_retry_max_rounds: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_runtime_fields(self) -> RewardConfig:
        from img_eval.evaluators.reward_registry import get_reward_manifest, list_reward_backends

        self.backend = self.backend.strip()
        if not self.backend:
            self.backend = "pickscore"
        normalized_backend = self.backend.lower()

        try:
            manifest = get_reward_manifest(normalized_backend)
        except KeyError as exc:
            known = ", ".join(list_reward_backends())
            raise ValueError(f"Unknown reward_model.backend={self.backend!r}. Use one of [{known}].") from exc

        supported_backends = manifest.supported_inference_backends
        if self.inference_backend not in supported_backends:
            supported = ", ".join(sorted(supported_backends))
            raise ValueError(
                "reward_model.inference_backend is not supported by reward_model.backend. "
                f"backend={self.backend!r} inference_backend={self.inference_backend!r} supported=[{supported}]"
            )

        if self.inference_backend == "openai" and self.openai is None:
            raise ValueError("reward_model.openai must be configured when reward_model.inference_backend='openai'")
        if self.inference_backend != "openai" and self.openai is not None:
            raise ValueError("reward_model.openai is only valid when reward_model.inference_backend='openai'")
        manifest.check_profile(self.backend_kwargs)

        self.device = self.device.strip() or "auto"
        return self


_DEFAULT_OUTPUT_DIR = "outputs"


def _reject_empty_dataset_limit(value: int | None) -> int | None:
    """``dataset_limit`` is -1 (every document) or a number of documents: 0 would leave a run nothing to do."""
    if value == 0:
        raise ValueError(
            "evaluation.dataset_limit: 0 selects no document. Set -1 for every document, or the number of documents "
            "to run."
        )
    return value


class RunConfig(BaseModel):
    """One model × benchmark run, resolved from the launch file and the benchmark. Its defaults are the defaults
    of the launch file's keys."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    model_path: str
    adapter: str | None = None
    # Model-specific keys of the launch file's ``generation`` section (width, dtype, ...), passed to the adapter.
    adapter_kwargs: dict[str, Any] = Field(default_factory=dict)
    output_format: OutputFormat = "png"
    batch_size: int = Field(default=1, ge=1)
    overwrite_existing: bool = True
    # True: a resumed run does not ask again for the images its provider refused for the same request and settings.
    keep_refusals: bool = False
    images_per_prompt: int = Field(default=1, ge=1)
    # Sample k of every prompt is generated with seed + k (Instance.seed).
    seed: int = Field(default=0, ge=0)
    dataset_limit: int = Field(default=-1, ge=-1)

    benchmark: str
    benchmark_args: dict[str, Any] = Field(default_factory=dict)
    dataset_dir: str | None = None
    eval_random_sample: bool = False
    log_judge_responses: bool = False
    overwrite_responses: bool = True
    evaluator: EvaluatorType | None = None
    mllm_as_judge: JudgeConfig | None = None
    reward_model: RewardConfig | None = None

    # Root of the run bundles (``general.output_dir``; an absolute path once a launch file is loaded); see cli_paths.
    output_dir: str = _DEFAULT_OUTPUT_DIR
    launch_path: str = ""

    @field_validator("output_format", mode="before")
    @classmethod
    def _lowercase_output_format(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    _check_dataset_limit = field_validator("dataset_limit")(_reject_empty_dataset_limit)

    @model_validator(mode="after")
    def validate_run(self) -> RunConfig:
        self.model_path = str(self.model_path).strip()
        if not self.model_path:
            raise ValueError("generation.model_path must not be empty: set a Hub id or a local path.")
        if self.model_path.startswith("~"):
            # A local path: Hub loaders would take an unexpanded "~/..." for an invalid repo id.
            self.model_path = str(Path(self.model_path).expanduser())
        if self.evaluator == "mllm_as_judge" and self.mllm_as_judge is None:
            raise ValueError("mllm_as_judge must be configured when evaluator='mllm_as_judge'")
        if self.evaluator == "reward_model" and self.reward_model is None:
            raise ValueError("reward_model must be configured when evaluator='reward_model'")
        if self.keep_refusals and self.overwrite_existing:
            raise ValueError(
                "generation.keep_refusals: true keeps the refusals of a run that is resumed; set "
                "generation.overwrite_existing: false with it (true asks for every image again)."
            )
        return self


# The keys of the launch file's generation section that configure the run (RunConfig fields of the same names,
# besides model_name and model_path). Every other key of the section goes to the adapter.
_GENERATION_RUN_KEYS = (
    "adapter",
    "output_format",
    "batch_size",
    "overwrite_existing",
    "keep_refusals",
    "images_per_prompt",
    "seed",
)


def parse_benchmark_names(raw: str | list[str]) -> list[str]:
    """Parse a benchmark field value into a list of benchmark names.

    Accepts a single name, a comma-separated string, or a list of strings.
    """
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    return [s.strip() for s in str(raw).split(",") if s.strip()]


@dataclass(frozen=True)
class LaunchConfig:
    """A launch file resolved into one run per benchmark, in the order the file lists them."""

    path: Path
    runs: tuple[RunConfig, ...]
    num_gpu: int
    skip_evaluation: bool
    # Resolve relative launch paths against this directory in every Accelerate worker.
    working_dir: Path

    def run(self, benchmark: str) -> RunConfig:
        for run in self.runs:
            if run.benchmark == benchmark:
                return run
        raise ValueError(f"Benchmark {benchmark!r} is not listed in {self.path}")


class PipelineRunGeneralConfig(BaseModel):
    """General runtime controls for one-file launch configs."""

    model_config = ConfigDict(extra="forbid")

    num_gpu: int = Field(default=1, ge=1)
    skip_evaluation: bool = False
    dataset_dir: str | None = None
    output_dir: str | None = None


class PipelineRunGenerationConfig(BaseModel):
    """Generation section for one-file launch configs."""

    model_config = ConfigDict(extra="allow")

    model_name: str
    model_path: str

    @model_validator(mode="before")
    @classmethod
    def reject_cross_section_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        forbidden = sorted(
            {
                "benchmark",
                "benchmark_args",
                "dataset_limit",
                "eval_random_sample",
                "num_gpu",
                "skip_evaluation",
                "dataset_dir",
                "output_dir",
                "general",
                "evaluation",
            }.intersection(data)
        )
        if forbidden:
            raise ValueError(
                f"generation section contains non-generation fields. Move these keys to the proper section: {forbidden}"
            )
        return data


class PipelineRunEvaluationConfig(BaseModel):
    """Evaluation section for one-file launch configs.

    ``benchmark`` accepts a single name, a comma-separated string, or a YAML list::

        evaluation:
          benchmark: drawbench
          benchmark: drawbench, sciencet2i
          benchmark:
            - drawbench
            - sciencet2i

    ``evaluator_config`` specifies which evaluator to use. Exactly one of
    ``mllm_as_judge_config`` or ``reward_model_config`` must be present::

        evaluator_config:
          mllm_as_judge_config:
            config_path: remote_config.yaml

        evaluator_config:
          reward_model_config:
            backend: unifiedreward
            config_path: reward_config.yaml

    Config paths resolve relative to ``configs/eval/``.
    """

    model_config = ConfigDict(extra="forbid")

    benchmark: str | list[str]
    evaluator_config: dict[str, Any] | None = None
    benchmark_args: dict[str, Any] | None = None
    dataset_limit: int | None = Field(default=None, ge=-1)
    eval_random_sample: bool | None = None
    log_judge_responses: bool | None = None
    overwrite_responses: bool | None = None

    _check_dataset_limit = field_validator("dataset_limit")(_reject_empty_dataset_limit)

    @field_validator("benchmark", mode="before")
    @classmethod
    def _normalize_benchmark(cls, v: Any) -> str | list[str]:
        if isinstance(v, list):
            names = [str(item).strip() for item in v if str(item).strip()]
            if not names:
                raise ValueError("evaluation.benchmark list must not be empty")
            return names if len(names) > 1 else names[0]
        if isinstance(v, str):
            names = [s.strip() for s in v.split(",") if s.strip()]
            if not names:
                raise ValueError("evaluation.benchmark must be a non-empty string")
            return names if len(names) > 1 else names[0]
        raise ValueError(f"evaluation.benchmark must be a string or list, got {type(v).__name__}")


class PipelineRunFileConfig(BaseModel):
    """Single-file run config schema for ``img_eval <config.yaml>``."""

    model_config = ConfigDict(extra="forbid")

    generation: PipelineRunGenerationConfig
    general: PipelineRunGeneralConfig = Field(default_factory=PipelineRunGeneralConfig)
    evaluation: PipelineRunEvaluationConfig

    @model_validator(mode="before")
    @classmethod
    def enforce_sectioned_layout(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        missing = sorted({"generation", "evaluation"}.difference(data))
        if missing:
            raise ValueError(
                "Launch config must define required sections 'generation' and 'evaluation'. "
                f"Missing sections: {missing}"
            )
        return data


def _deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge dictionaries with override precedence."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _infer_config_root_from_launch_path(launch_path: Path, fallback_root: Path) -> Path:
    """Find the config root for a launch file in its ``models/`` or ``runs/`` directory.

    Use ``fallback_root`` unless that root contains ``eval/`` or ``models/``.
    """
    parent = launch_path.parent
    if parent.name in {"models", "runs"}:
        candidate = parent.parent.resolve()
        # Include eval/ when detecting a custom root for evaluator-only configs.
        if any((candidate / name).exists() for name in ("eval", "models")):
            return candidate
    return fallback_root


def _validate_benchmark_name(benchmark: str) -> None:
    """Validate benchmark name from registered benchmark plugins."""
    from img_eval.benchmarks.manager import list_benchmarks

    available = list_benchmarks()
    if benchmark in available:
        return
    raise ValueError(
        f"Unsupported benchmark={benchmark!r}. Available benchmark names: {', '.join(available) or '(none)'}"
    )


def _load_mllm_as_judge_config(path: Path) -> JudgeConfig:
    """Load a standalone MLLM-as-judge config file."""
    raw = load_yaml(path)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"mllm_as_judge config must be a mapping: {path}")

    cfg = JudgeConfig.model_validate(raw)
    cfg._source_path = str(path)
    return cfg


def _load_reward_openai_config(path: Path) -> RewardOpenAIConfig:
    """Load a standalone reward-model OpenAI config file."""
    raw = load_yaml(path)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"reward_model.openai config must be a mapping: {path}")

    cfg = RewardOpenAIConfig.model_validate(raw)
    cfg._source_path = str(path)
    return cfg


def _checkout_eval_dir() -> Path | None:
    """``configs/eval/`` of the source checkout this package runs from (an editable install), with the evaluator
    configs that ship with it. None for a package installed as a wheel, which has no ``configs/``."""
    directory = Path(__file__).resolve().parents[2] / "configs" / "eval"
    return directory if directory.is_dir() else None


def _evaluator_config_dirs(config_root: Path) -> list[Path]:
    """Where a relative evaluator ``config_path`` is looked up: the config root's ``eval/`` first, then the
    checkout's, so that ``config_path: reward.yaml`` works from any directory and a file of one's own wins."""
    directories = [config_root / "eval"]
    checkout = _checkout_eval_dir()
    if checkout is not None and checkout.resolve() != directories[0].resolve():
        directories.append(checkout)
    return directories


def _resolve_config_path(config_ref: str, directories: list[Path], context: str) -> Path:
    """An absolute ``config_path`` as it is; a relative one in the first of ``directories`` that has the file."""
    reference = Path(config_ref).expanduser()
    candidates = [reference] if reference.is_absolute() else [directory / reference for directory in directories]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    looked_for = " or ".join(str(candidate.resolve()) for candidate in candidates)
    raise FileNotFoundError(f"{context} references config_path={config_ref!r}, but there is no {looked_for}")


def _load_reward_model_backend_profile(path: Path, backend: str) -> dict[str, Any]:
    """Load one backend profile from a reward-model profile config file."""
    raw = load_yaml(path)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"reward_model_config file must be a mapping: {path}")

    profile = raw.get(backend)
    if not isinstance(profile, dict):
        available = sorted(str(key) for key in raw)
        raise ValueError(
            f"reward_model_config file {path} is missing backend={backend!r} mapping. Available backends: {available}"
        )

    return dict(profile)


def _materialize_evaluator_from_launch(
    evaluator_config: dict[str, Any],
    evaluator_dirs: list[Path],
) -> tuple[EvaluatorType, JudgeConfig | None, RewardConfig | None]:
    """Materialize evaluator config refs from launch file into runtime payloads.

    ``evaluator_config`` must contain exactly one of ``mllm_as_judge_config`` or
    ``reward_model_config``.  A relative config path is looked up in *evaluator_dirs*, in order
    (``_evaluator_config_dirs``).
    """
    mllm_ref = evaluator_config.get("mllm_as_judge_config")
    reward_ref = evaluator_config.get("reward_model_config")

    unknown = sorted(set(evaluator_config) - {"mllm_as_judge_config", "reward_model_config"})
    if unknown:
        raise ValueError(
            f"evaluator_config contains unknown keys {unknown}. "
            "Only 'mllm_as_judge_config' and 'reward_model_config' are allowed."
        )
    if mllm_ref is not None and reward_ref is not None:
        raise ValueError(
            "evaluator_config defines both mllm_as_judge_config and reward_model_config. "
            "Provide exactly one."
        )
    if mllm_ref is None and reward_ref is None:
        raise ValueError(
            "evaluator_config must define mllm_as_judge_config or reward_model_config."
        )

    if mllm_ref is not None:
        if not isinstance(mllm_ref, dict):
            raise ValueError("evaluator_config.mllm_as_judge_config must be a mapping")
        config_path = mllm_ref.get("config_path")
        if not isinstance(config_path, str) or not config_path.strip():
            raise ValueError("evaluator_config.mllm_as_judge_config.config_path is required")
        resolved = _resolve_config_path(
            config_path.strip(), evaluator_dirs, context="evaluator_config.mllm_as_judge_config"
        )
        judge_cfg = _load_mllm_as_judge_config(resolved)
        return "mllm_as_judge", judge_cfg, None

    # reward_model path
    if not isinstance(reward_ref, dict):
        raise ValueError("evaluator_config.reward_model_config must be a mapping")
    backend = reward_ref.get("backend")
    if not isinstance(backend, str) or not backend.strip():
        raise ValueError("evaluator_config.reward_model_config.backend is required")
    backend = backend.strip().lower()

    config_path = reward_ref.get("config_path")
    if not isinstance(config_path, str) or not config_path.strip():
        raise ValueError("evaluator_config.reward_model_config.config_path is required")
    resolved = _resolve_config_path(
        config_path.strip(), evaluator_dirs, context="evaluator_config.reward_model_config"
    )
    reward_payload = _load_reward_model_backend_profile(path=resolved, backend=backend)
    reward_payload["backend"] = backend

    nested_config_ref = reward_payload.pop("config_path", None)
    if nested_config_ref is not None:
        if not isinstance(nested_config_ref, str):
            raise ValueError(
                f"reward backend profile for backend={backend!r} in {resolved} has invalid "
                f"config_path type: {type(nested_config_ref).__name__}"
            )
        nested_token = nested_config_ref.strip()
        if not nested_token:
            raise ValueError(
                f"reward backend profile for backend={backend!r} in {resolved} has empty config_path"
            )
        inference_backend = reward_payload.get("inference_backend")
        if inference_backend != "openai":
            raise ValueError(
                f"reward backend profile for backend={backend!r} in {resolved} uses config_path "
                "but inference_backend is not 'openai'"
            )
        openai_cfg_path = _resolve_config_path(
            nested_token,
            [resolved.parent],
            context=f"reward backend profile for backend={backend!r} in {resolved}",
        )
        reward_openai_cfg = _load_reward_openai_config(openai_cfg_path)
        reward_payload["openai"] = reward_openai_cfg

    reward_cfg = RewardConfig.model_validate(reward_payload)
    return "reward_model", None, reward_cfg


def load_launch_config(path: str | Path, config_root: str | Path = "configs") -> LaunchConfig:
    """Load a one-file launch config for ``img_eval <config.yaml>``: one ``RunConfig`` per listed benchmark.

    The launch file's ``benchmark_args`` are merged over the benchmark's own key by key (nested mappings
    recursively; lists and other values are replaced).
    """
    launch_path = Path(path).resolve()
    if not launch_path.exists():
        raise FileNotFoundError(f"Launch config not found: {launch_path}")

    raw = load_yaml(launch_path)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"Launch config must be a mapping: {launch_path}")
    launch_cfg = PipelineRunFileConfig.model_validate(raw)

    root = _infer_config_root_from_launch_path(launch_path, fallback_root=Path(config_root).resolve())
    adapter_kwargs = launch_cfg.generation.model_dump(mode="python", exclude_none=True)
    model_name, model_path = adapter_kwargs.pop("model_name"), adapter_kwargs.pop("model_path")
    run_options = {key: adapter_kwargs.pop(key) for key in _GENERATION_RUN_KEYS if key in adapter_kwargs}
    _check_adapter_name(model_name, run_options.get("adapter"))

    benchmark_names = parse_benchmark_names(launch_cfg.evaluation.benchmark)
    if not benchmark_names:
        raise ValueError("evaluation.benchmark must be a non-empty string")
    for benchmark_name in benchmark_names:
        _validate_benchmark_name(benchmark_name)

    from img_eval.benchmarks.manager import get_benchmark_defaults, normalize_benchmark_args

    evaluation = launch_cfg.evaluation
    # Resolve paths before loading adapters so working-directory changes cannot move the run bundle.
    output_dir = _absolute_path(_first_set(launch_cfg.general.output_dir, _DEFAULT_OUTPUT_DIR))
    dataset_dir = launch_cfg.general.dataset_dir
    if dataset_dir is not None:
        dataset_dir = _absolute_path(dataset_dir)
    runs: list[RunConfig] = []
    for benchmark_name in benchmark_names:
        benchmark_args = get_benchmark_defaults(benchmark_name).get("benchmark_args", {})
        if evaluation.benchmark_args is not None:
            # Key by key: the launch file's keys win, the keys it leaves out keep the benchmark's defaults.
            benchmark_args = _deep_merge_dict(benchmark_args, dict(evaluation.benchmark_args))
        benchmark_args = normalize_benchmark_args(benchmark_name, benchmark_args)

        runs.append(
            RunConfig(
                model_name=model_name,
                model_path=model_path,
                adapter_kwargs=adapter_kwargs,
                **run_options,
                dataset_limit=_first_set(evaluation.dataset_limit, -1),
                benchmark=benchmark_name,
                benchmark_args=benchmark_args,
                dataset_dir=dataset_dir,
                eval_random_sample=bool(evaluation.eval_random_sample),
                log_judge_responses=bool(evaluation.log_judge_responses),
                overwrite_responses=bool(_first_set(evaluation.overwrite_responses, True)),
                output_dir=output_dir,
                launch_path=str(launch_path),
            )
        )

    # The evaluator is resolved after the runs, so generation-section errors are reported first.
    if evaluation.evaluator_config is not None:
        evaluator, judge_cfg, reward_cfg = _materialize_evaluator_from_launch(
            evaluation.evaluator_config, _evaluator_config_dirs(root)
        )
        runs = [
            RunConfig(**{**dict(run), "evaluator": evaluator, "mllm_as_judge": judge_cfg, "reward_model": reward_cfg})
            for run in runs
        ]
    elif not launch_cfg.general.skip_evaluation:
        raise ValueError(
            "evaluation.evaluator_config is required when skip_evaluation is false. "
            "Set evaluator_config.mllm_as_judge_config or evaluator_config.reward_model_config."
        )
    for run in runs:
        _check_judge_can_score(run)
        _check_judged_images_per_prompt(run)
        _check_grouped_reward_images_per_prompt(run)
    if not launch_cfg.general.skip_evaluation:
        _check_remote_api_keys(runs[0])
    return LaunchConfig(
        path=launch_path,
        runs=tuple(runs),
        num_gpu=int(launch_cfg.general.num_gpu),
        skip_evaluation=bool(launch_cfg.general.skip_evaluation),
        working_dir=Path.cwd(),
    )


def _check_adapter_name(model_name: str, adapter: str | None) -> None:
    """Reject an adapter name that nothing registers, before a dataset is loaded for a model that cannot be built.

    The built-in adapters are found by the names their files register, without importing them (an adapter's
    libraries are imported when the model is built). A reference to a class of your own, ``<module>:<name>``, is
    known only once it is imported and is not checked here.
    """
    key, name = ("adapter", adapter) if adapter else ("model_name", model_name)
    if ":" in name or "." in name:
        return
    from img_eval.inference.registry import registered_model_names
    from img_eval.models import adapter_module_index

    known = sorted({*adapter_module_index(), *registered_model_names()})
    if name not in known:
        hint = "" if adapter else " (model_name selects the adapter unless generation.adapter names one)"
        raise ValueError(f"Unsupported generation.{key}={name!r}{hint}. Available adapters: {', '.join(known)}")


def _check_remote_api_keys(run: RunConfig) -> None:
    """Reject a remote judge or reward API without a key before anything is generated for it.

    Every endpoint needs a key: its own ``api_key``, or ``OPENAI_API_KEY``. A server that img_eval starts itself
    (``backend: local``) needs none.
    """
    if run.evaluator == "mllm_as_judge" and run.mllm_as_judge is not None:
        apis = run.mllm_as_judge.remote_api_configs()
        what, keys = "Remote judge", "mllm_as_judge.api.api_key / mllm_as_judge.api_pool[*].api_key"
        remote = run.mllm_as_judge.backend == "remote"
    elif run.reward_model is not None and run.reward_model.openai is not None:
        apis = [run.reward_model.openai.api]
        what, keys = "Reward model", "reward_model.openai.api.api_key"
        remote = run.reward_model.openai.backend == "remote"
    else:
        return
    if not remote or (os.getenv("OPENAI_API_KEY") or "").strip():
        return
    if any(not (api.api_key or "").strip() for api in apis):
        raise ValueError(
            f"{what} API key is required but not configured. Set {keys} or OPENAI_API_KEY. "
            "A server without authentication (vLLM started without --api-key) accepts any value, "
            "e.g. api_key: EMPTY."
        )


def _check_judge_can_score(run: RunConfig) -> None:
    """Reject a judge for a benchmark that only reward models score.

    Without the benchmark's ``process_results`` and ``aggregate_results`` hooks nothing turns a judge's replies into
    scores; the run would find that out after generating every image and asking the judge about each.
    """
    if run.evaluator != "mllm_as_judge":
        return
    from img_eval.benchmarks.manager import get_benchmark_spec

    spec = get_benchmark_spec(run.benchmark)
    missing = [hook for hook in ("process_results", "aggregate_results") if getattr(spec, hook) is None]
    if missing:
        raise ValueError(
            f"Benchmark '{run.benchmark}' cannot be scored by an MLLM judge: its benchmark.yaml declares no "
            f"{' and no '.join(missing)} hook, so only reward models score it. Use "
            "evaluation.evaluator_config.reward_model_config instead of mllm_as_judge_config."
        )


def _check_judged_images_per_prompt(run: RunConfig) -> None:
    """Reject configurations that send a judge more images per prompt than its benchmark scores.

    Random sampling allows a benchmark to judge one of several generated images.
    """
    from img_eval.benchmarks.manager import get_benchmark_spec

    limit = get_benchmark_spec(run.benchmark).judge_images_per_prompt
    if run.evaluator != "mllm_as_judge" or limit is None or run.eval_random_sample or run.images_per_prompt <= limit:
        return
    raise ValueError(
        f"Benchmark '{run.benchmark}' judges {limit} image(s) per prompt, but images_per_prompt="
        f"{run.images_per_prompt} with eval_random_sample: false would score only the first. Set "
        "evaluation.eval_random_sample: true (one random image per prompt is judged), or images_per_prompt: "
        f"{limit}."
    )


def _check_grouped_reward_images_per_prompt(run: RunConfig) -> None:
    """Require at least two unsampled images per prompt for groupwise reward models such as DreamSim."""
    if run.evaluator != "reward_model" or run.reward_model is None:
        return
    from img_eval.evaluators.reward_registry import get_reward_manifest

    backend = run.reward_model.backend
    if not get_reward_manifest(backend).model_type.groups_by_prompt:
        return
    if run.images_per_prompt >= 2 and not run.eval_random_sample:
        return
    changes = []
    if run.images_per_prompt < 2:
        changes.append(f"generation.images_per_prompt >= 2 (got {run.images_per_prompt})")
    if run.eval_random_sample:
        changes.append("evaluation.eval_random_sample: false (true scores one random image per prompt)")
    raise ValueError(
        f"Reward backend '{backend}' compares the images of each prompt, so it needs at least two of them: set "
        f"{' and '.join(changes)}."
    )


def _first_set(value: Any, default: Any) -> Any:
    return default if value is None else value


def _absolute_path(path: str | Path) -> str:
    return os.path.abspath(Path(path).expanduser())
