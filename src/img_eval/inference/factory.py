"""Factory for building registered T2I model adapters."""

from __future__ import annotations

import importlib
import inspect
from typing import Any, cast

from img_eval.config import RunConfig
from img_eval.inference.base import BaseImageModel
from img_eval.inference.registry import _MODEL_MANIFESTS, ModelTarget, get_t2i_target
from img_eval.utils.logging import quiet_progress_bars


def _import_target_from_ref(ref: str) -> ModelTarget:
    """Import model target from ``<module>:<name>`` or ``<module>.<name>``."""

    module_name: str
    attr_name: str
    if ":" in ref:
        module_name, _, attr_name = ref.partition(":")
    else:
        module_name, _, attr_name = ref.rpartition(".")

    module_name = module_name.strip()
    attr_name = attr_name.strip()
    if not module_name or not attr_name:
        raise ValueError(f"Invalid adapter reference {ref!r}. Expected '<module>:<name>' or '<module>.<name>'.")

    module = importlib.import_module(module_name)
    target = getattr(module, attr_name)
    if not callable(target):
        raise TypeError(f"Adapter reference {ref!r} resolved to non-callable object")
    return cast(ModelTarget, target)


def resolve_adapter(target_name: str) -> ModelTarget:
    """Resolve a registered adapter name or an out-of-tree ``<module>:<name>`` reference (no built-in discovery)."""

    if target_name in _MODEL_MANIFESTS or (":" not in target_name and "." not in target_name):
        return get_t2i_target(target_name)
    try:
        return _import_target_from_ref(target_name)
    except Exception as exc:
        raise ValueError(
            f"Unsupported model adapter reference {target_name!r}. "
            "Use a registered adapter name or '<module>:<name>'."
        ) from exc


def _build_model_kwargs(cfg: RunConfig) -> dict[str, Any]:
    kwargs = dict(cfg.adapter_kwargs)
    kwargs.setdefault("model_name", cfg.model_name)
    kwargs.setdefault("model_path", cfg.model_path)
    return kwargs


def _target_prefers_cfg(target: ModelTarget) -> bool:
    if isinstance(target, type):
        return False

    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return False

    return "cfg" in signature.parameters


def _instantiate_target(target: ModelTarget, cfg: RunConfig, model_kwargs: dict[str, Any]) -> BaseImageModel:
    model = target(cfg) if _target_prefers_cfg(target) else target(**model_kwargs)

    if not isinstance(model, BaseImageModel):
        raise TypeError(f"Model target returned invalid type {type(model).__name__}. Expected BaseImageModel.")
    return model


def build_t2i_model(cfg: RunConfig) -> BaseImageModel:
    """Build a registered or external image adapter from the launch config."""

    target_name = cfg.adapter or cfg.model_name
    target = resolve_adapter(target_name)
    quiet_progress_bars()  # suppress progress bars from adapter libraries during loading
    model_kwargs = _build_model_kwargs(cfg)
    return _instantiate_target(target, cfg=cfg, model_kwargs=model_kwargs)
