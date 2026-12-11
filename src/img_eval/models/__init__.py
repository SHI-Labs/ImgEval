"""Discover model adapters by their ``@register_image_model`` declarations.

``load_model_plugin`` imports only the requested adapter, isolating optional dependencies.
``discover_model_plugins`` imports all adapters for listing and fallback lookup.
"""

from __future__ import annotations

import functools
import importlib
import logging
import pkgutil
import re
from pathlib import Path

from img_eval.inference.base import BaseImageModel

logger = logging.getLogger(__name__)

_PACKAGE_DIR = Path(__file__).resolve().parent
_REGISTRATION_RE = re.compile(r"""@register_image_model\(\s*["']([^"']+)["']\s*\)""")

_DISCOVERED = False
_IMPORTED_MODULES: tuple[str, ...] = ()
_SKIPPED_MODULES: dict[str, str] = {}


@functools.cache
def adapter_module_index() -> dict[str, str]:
    """Map each built-in adapter name to the module that registers it, by scanning the sources."""

    index: dict[str, str] = {}
    for path in sorted(_PACKAGE_DIR.glob("*.py")):
        if path.stem.startswith("_"):
            continue
        for name in _REGISTRATION_RE.findall(path.read_text(encoding="utf-8")):
            index.setdefault(name.strip(), path.stem)
    return index


def load_model_plugin(name: str) -> bool:
    """Import the built-in adapter module that registers ``name``; return False if no module declares it."""

    module_basename = adapter_module_index().get(str(name).strip())
    if module_basename is None:
        return False
    try:
        importlib.import_module(f"{__name__}.{module_basename}")
    except ImportError as exc:
        _SKIPPED_MODULES[module_basename] = str(exc)
        raise ImportError(
            f"Model adapter {name!r} ({__name__}.{module_basename}) cannot be imported: {exc}"
        ) from exc
    return True


def discover_model_plugins() -> tuple[str, ...]:
    """Import every built-in adapter module once; modules that fail to import are skipped and reported."""

    global _DISCOVERED
    global _IMPORTED_MODULES

    if _DISCOVERED:
        return _IMPORTED_MODULES

    imported: list[str] = []
    for module_info in pkgutil.iter_modules([str(_PACKAGE_DIR)]):
        module_basename = module_info.name
        if module_basename.startswith("_"):
            continue

        module_name = f"{__name__}.{module_basename}"
        try:
            importlib.import_module(module_name)
        except ImportError as exc:
            # ImportError also catches incompatible dependency versions with missing exports.
            reason = str(exc)
            _SKIPPED_MODULES[module_basename] = reason
            logger.info(
                "Skipping model plugin %s because an optional dependency is missing: %s",
                module_basename,
                reason,
            )
            continue
        imported.append(module_name)

    _IMPORTED_MODULES = tuple(sorted(imported))
    _DISCOVERED = True
    return _IMPORTED_MODULES


def get_skipped_model_plugins() -> dict[str, str]:
    """Return built-in model plugins skipped due to missing optional dependencies."""

    discover_model_plugins()
    return dict(_SKIPPED_MODULES)


__all__ = [
    "BaseImageModel",
    "adapter_module_index",
    "discover_model_plugins",
    "get_skipped_model_plugins",
    "load_model_plugin",
]
