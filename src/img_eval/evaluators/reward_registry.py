"""Registry for reward models."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import pkgutil
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from img_eval.evaluators.reward_base import BaseRewardModel

RewardInferenceBackend = Literal["accelerate", "openai"]
RewardModelType = type[BaseRewardModel]


@dataclass(frozen=True)
class RewardManifest:
    """Declarative reward model registration payload."""

    backend_id: str
    model_type: RewardModelType
    supported_inference_backends: tuple[RewardInferenceBackend, ...]

    def backend_kwargs_keys(self) -> frozenset[str] | None:
        """The keys a profile's ``backend_kwargs`` may hold: the parameters of the backend's ``__init__``, which its
        ``from_config`` fills from them. None, any key, when ``__init__`` takes ``**kwargs``."""
        init = self.model_type.__init__
        if init is object.__init__:
            return frozenset()
        parameters = list(inspect.signature(init).parameters.values())[1:]  # without self
        if any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters):
            return None
        named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        return frozenset(parameter.name for parameter in parameters if parameter.kind in named)

    def missing_packages(self) -> list[str]:
        """The packages the backend declares (``required_packages``) that this environment cannot import. They are
        looked up, not imported."""
        return [
            name
            for name in self.model_type.required_packages
            if name not in sys.modules and importlib.util.find_spec(name) is None
        ]

    def check_profile(self, backend_kwargs: Mapping[str, Any]) -> None:
        """Raise ``ValueError`` for a profile this backend cannot run as written. Called when the launch file is
        loaded: a ``backend_kwargs`` key the backend does not take would otherwise be dropped without a word, and a
        package that is not installed would only be missed once every image is generated."""
        known = self.backend_kwargs_keys()
        unknown = [] if known is None else sorted(str(key) for key in backend_kwargs if key not in known)
        if unknown:
            raise ValueError(
                f"reward_model.backend_kwargs: unknown key{'s' if len(unknown) > 1 else ''} "
                f"{', '.join(repr(key) for key in unknown)} for backend {self.backend_id!r}. "
                f"Keys it takes: {', '.join(sorted(known or ())) or 'none'}."
            )
        missing = self.missing_packages()
        if missing:
            install = self.model_type.install_command
            raise ValueError(
                f"Reward backend {self.backend_id!r} needs the package{'s' if len(missing) > 1 else ''} "
                f"{', '.join(missing)}, which this Python environment ({sys.executable}) cannot import."
                + (f" Install with: {install}" if install else "")
            )


_REWARD_MANIFESTS: dict[str, RewardManifest] = {}
_REWARDS_MODELS_PACKAGE = "img_eval.evaluators.rewards"


def _normalize_backend_name(name: str) -> str:
    token = str(name).strip().lower()
    if not token:
        raise ValueError("Reward backend name cannot be empty")
    return token


def _normalize_supported_inference_backends(
    values: tuple[RewardInferenceBackend, ...],
) -> tuple[RewardInferenceBackend, ...]:
    normalized: list[RewardInferenceBackend] = []
    seen: set[str] = set()
    for value in values:
        token = str(value).strip().lower()
        if token not in {"accelerate", "openai"}:
            raise ValueError(f"Unsupported reward inference backend token: {value!r}")
        if token in seen:
            continue
        seen.add(token)
        normalized.append("accelerate" if token == "accelerate" else "openai")
    if not normalized:
        raise ValueError("supported_inference_backends cannot be empty")
    return tuple(normalized)


def _ensure_reward_backend_loaded(name: str) -> None:
    backend_id = _normalize_backend_name(name)
    if backend_id in _REWARD_MANIFESTS:
        return

    module_name = f"{_REWARDS_MODELS_PACKAGE}.{backend_id}"
    try:
        importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            return
        raise


def register_reward_model(
    name: str,
    *,
    supported_inference_backends: tuple[RewardInferenceBackend, ...],
) -> Callable[[RewardModelType], RewardModelType]:
    """Decorator to register one reward model class by canonical backend id."""
    backend_id = _normalize_backend_name(name)
    supported = _normalize_supported_inference_backends(supported_inference_backends)

    def decorator(model_type: RewardModelType) -> RewardModelType:
        if not issubclass(model_type, BaseRewardModel):
            raise TypeError(f"Registered reward model must inherit BaseRewardModel; got {model_type.__name__}")

        _REWARD_MANIFESTS[backend_id] = RewardManifest(
            backend_id=backend_id,
            model_type=model_type,
            supported_inference_backends=supported,
        )
        return model_type

    return decorator


def get_reward_manifest(name: str) -> RewardManifest:
    """Get reward registration payload by canonical backend id."""
    backend_id = _normalize_backend_name(name)
    _ensure_reward_backend_loaded(backend_id)
    manifest = _REWARD_MANIFESTS.get(backend_id)
    if manifest is None:
        raise KeyError(f"Unknown reward backend {name!r}")
    return manifest


def list_reward_backends() -> list[str]:
    """List known reward backend names."""
    discovered: set[str] = set(_REWARD_MANIFESTS)
    package = importlib.import_module(_REWARDS_MODELS_PACKAGE)
    for module in pkgutil.iter_modules(package.__path__):
        module_name = module.name.strip().lower()
        if not module_name or module_name.startswith("_"):
            continue
        try:
            _ensure_reward_backend_loaded(module_name)
        except Exception:
            continue
        if module_name in _REWARD_MANIFESTS:
            discovered.add(module_name)
    return sorted(discovered)
