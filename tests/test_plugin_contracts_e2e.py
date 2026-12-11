"""Contract snapshots for what plugin authors and users depend on; core refactors must keep them unchanged.

- `plugin_api.json`: import paths, signatures and fields of the model / runtime / reward plugin API.
- `launch_schema.json`: JSON schema of the one-file launch YAML (`PipelineRunFileConfig`).
- `model_configs.json`: for every `configs/models/*.yaml`, the settings that reach the adapter constructor, the
  generation loop and the evaluator. When config internals are refactored, only `_effective_settings` may change.

Regenerate after an intentional change with `IMG_EVAL_UPDATE_GOLDEN=1 pytest tests/test_plugin_contracts_e2e.py`.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import os
from pathlib import Path
from typing import Any

import pytest

from img_eval.config import PipelineRunFileConfig, load_launch_config
from tests.golden_support import REPO_ROOT, assert_matches_golden

PLUGIN_API = {
    "img_eval.inference.base": ["BaseImageModel", "Instance", "Refusal", "load_rgb_image"],
    "img_eval.inference.registry": ["register_image_model"],
    "img_eval.runtime_types": ["ConditioningImage", "GeneratedImageRef", "PreviousTurnOutput"],
    "img_eval.evaluators.reward_base": ["BaseRewardModel"],
    "img_eval.evaluators.reward_registry": ["register_reward_model"],
    "img_eval.evaluators.backends.base": ["BackendRequest", "BackendResponse", "BaseBackend"],
    "img_eval.config": ["RewardConfig"],
}


def _describe(obj: Any) -> Any:
    if inspect.isfunction(obj):
        return {"signature": str(inspect.signature(obj))}
    if not inspect.isclass(obj):
        return {"type": type(obj).__name__}

    description: dict[str, Any] = {}
    if dataclasses.is_dataclass(obj):
        description["fields"] = {field.name: str(field.type) for field in dataclasses.fields(obj)}
    if hasattr(obj, "model_fields"):
        description["fields"] = {name: str(field.annotation) for name, field in obj.model_fields.items()}
    members = {}
    for name, member in vars(obj).items():
        if isinstance(member, property):
            members[name] = "property"
        elif isinstance(member, classmethod | staticmethod):
            members[name] = f"{type(member).__name__}{inspect.signature(member.__func__)}"
        elif inspect.isfunction(member) and (not name.startswith("__") or name == "__init__"):
            members[name] = str(inspect.signature(member))
    description["members"] = members
    attributes = {
        name: member
        for name, member in vars(obj).items()
        if not name.startswith("_") and isinstance(member, bool | int | float | str | type(None))
    }
    attributes.update({
        name: sorted(member)
        for name, member in vars(obj).items()
        if not name.startswith("_") and isinstance(member, frozenset)
    })
    if attributes:
        description["attributes"] = attributes
    if isinstance(getattr(obj, "_DTYPE_MAP", None), dict) and obj._DTYPE_MAP:
        description["dtype_keys"] = sorted(obj._DTYPE_MAP)
    return description


def test_plugin_api_contract() -> None:
    # Defining a plugin class fills the base class's lazily built _DTYPE_MAP.
    import img_eval.evaluators.rewards.dummy
    import img_eval.models.dummy  # noqa: F401

    snapshot = {
        f"{module_name}.{attr}": _describe(getattr(importlib.import_module(module_name), attr))
        for module_name, attrs in PLUGIN_API.items()
        for attr in attrs
    }
    assert_matches_golden("plugin_api", snapshot)


def test_launch_yaml_schema_contract() -> None:
    assert_matches_golden("launch_schema", PipelineRunFileConfig.model_json_schema())


def _normalize_paths(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace(str(REPO_ROOT), "<repo>").replace(str(Path.home()), "<home>")
    if isinstance(value, list | tuple):
        return [_normalize_paths(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize_paths(item) for key, item in value.items()}
    return value


def _effective_settings(path: Path) -> dict[str, Any]:
    launch = load_launch_config(path, config_root=REPO_ROOT / "configs")
    (run,) = launch.runs
    evaluation = run.model_dump(
        mode="json",
        include={
            "benchmark",
            "benchmark_args",
            "dataset_dir",
            "eval_random_sample",
            "evaluator",
            "log_judge_responses",
            "mllm_as_judge",
            "model_name",
            "model_path",
            "overwrite_responses",
            "reward_model",
        },
    )
    return _normalize_paths(
        {
            "num_gpu": launch.num_gpu,
            "skip_evaluation": launch.skip_evaluation,
            "output_dir": run.output_dir,
            "adapter": run.adapter or run.model_name,
            "adapter_kwargs": {"model_name": run.model_name, "model_path": run.model_path, **run.adapter_kwargs},
            "generation": {
                key: getattr(run, key)
                for key in (
                    "benchmark",
                    "benchmark_args",
                    "dataset_dir",
                    "output_format",
                    "batch_size",
                    "overwrite_existing",
                    "images_per_prompt",
                    "seed",
                    "dataset_limit",
                )
            },
            "evaluation": evaluation,
        }
    )


def test_model_launch_configs_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    for key in [key for key in os.environ if key.startswith("IMG_EVAL_INTERNAL_")]:
        monkeypatch.delenv(key)
    configs = sorted(path for path in (REPO_ROOT / "configs" / "models").glob("*.yaml") if path.stem != "template")
    assert configs, "no launch configs found"
    snapshot = {path.name: _effective_settings(path) for path in configs}
    assert_matches_golden("model_configs", snapshot)


def test_the_template_is_a_launch_config_once_its_model_is_filled_in(tmp_path: Path) -> None:
    """template.yaml names no model: as it is, it is rejected for that alone; with a model it loads."""
    template = REPO_ROOT / "configs" / "models" / "template.yaml"
    with pytest.raises(ValueError, match=r"Unsupported generation\.model_name='your_model_name'"):
        load_launch_config(template, config_root=REPO_ROOT / "configs")
    filled = tmp_path / "filled.yaml"
    filled.write_text(template.read_text(encoding="utf-8").replace("your_model_name", "sana"), encoding="utf-8")
    (run,) = load_launch_config(filled, config_root=REPO_ROOT / "configs").runs
    assert (run.model_name, run.model_path) == ("sana", "your-org/your-model")
