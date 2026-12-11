"""Registry for pluggable image model classes and builders."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from img_eval.inference.base import BaseImageModel

ModelClass = type[BaseImageModel]
ModelBuilder = Callable[..., BaseImageModel]
ModelTarget = ModelClass | ModelBuilder


@dataclass(frozen=True)
class ModelManifest:
    """Declarative model registration payload."""

    model_id: str
    target: ModelTarget


_MODEL_MANIFESTS: dict[str, ModelManifest] = {}


def register_image_model(name: str) -> Callable[[ModelTarget], ModelTarget]:
    """Register an adapter class or builder under a unique ``generation.model_name``."""

    canonical = str(name).strip()
    if not canonical:
        raise ValueError("register_image_model canonical model id cannot be empty")

    def decorator(target: ModelTarget) -> ModelTarget:
        if not callable(target):
            raise TypeError(f"Registered model target for '{canonical}' must be callable")

        if isinstance(target, type) and not issubclass(target, BaseImageModel):
            raise TypeError(
                f"Registered model class for '{canonical}' must inherit BaseImageModel; got {target.__name__}."
            )

        if canonical in _MODEL_MANIFESTS:
            raise ValueError(f"T2I model already registered: {canonical}")

        _MODEL_MANIFESTS[canonical] = ModelManifest(model_id=canonical, target=target)
        return target

    return decorator


def registered_model_names() -> list[str]:
    """The adapter names registered so far (by the adapter modules that have been imported)."""
    return sorted(_MODEL_MANIFESTS)


def get_t2i_manifest(name: str) -> ModelManifest:
    """Get a registration by name, importing only its matching built-in adapter when possible."""

    manifest = _MODEL_MANIFESTS.get(name)
    if manifest is None:
        from img_eval.models import discover_model_plugins, load_model_plugin

        load_model_plugin(name)
        manifest = _MODEL_MANIFESTS.get(name)
        if manifest is None:
            # Unknown name, or registered without a string literal: import every adapter, then look again.
            discover_model_plugins()
            manifest = _MODEL_MANIFESTS.get(name)
    if manifest is None:
        details = f"Unsupported model_name={name!r}. Available: {sorted(_MODEL_MANIFESTS)}"
        from img_eval.models import get_skipped_model_plugins

        skipped_plugins = get_skipped_model_plugins()
        if skipped_plugins:
            skipped_summary = ", ".join(f"{plugin} ({reason})" for plugin, reason in sorted(skipped_plugins.items()))
            details = f"{details}. Skipped built-in plugins due to missing optional dependencies: {skipped_summary}"
        raise ValueError(details)
    return manifest


def get_t2i_target(name: str) -> ModelTarget:
    """Get model class/builder by registry key."""

    return get_t2i_manifest(name).target
