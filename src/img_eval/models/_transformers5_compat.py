"""Compatibility shims for vendored transformers 4.x code running under 5.x.

Call ``install_all()`` to apply idempotent patches to transformers.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


def _install_rope_theta_alias() -> None:
    """Fall back to ``rope_parameters['rope_theta']`` when ``LlamaConfig.rope_theta`` is missing."""
    from transformers.models.llama.configuration_llama import LlamaConfig as _LC
    if getattr(_LC, "_img_eval_rope_theta_alias", False):
        return
    _orig = _LC.__getattribute__

    def _ga(self, key):
        try:
            return _orig(self, key)
        except AttributeError:
            if key == "rope_theta":
                rp = _orig(self, "__dict__").get("rope_parameters") or {}
                val = rp.get("rope_theta")
                if val is not None:
                    return val
            raise

    _LC.__getattribute__ = _ga
    _LC._img_eval_rope_theta_alias = True


# The default-RoPE functions in _install_rope_default_init and patch_vendored_rope_class re-create
# _compute_default_rope_parameters of transformers 4.57.1 (src/transformers/modeling_rope_utils.py in
# https://github.com/huggingface/transformers; Apache-2.0), changed to read rope_theta from config.rope_parameters,
# where transformers 5 keeps it. Copyright 2024 The HuggingFace Team. All rights reserved.
def _install_rope_default_init() -> None:
    """Re-register ``ROPE_INIT_FUNCTIONS['default']`` for legacy custom modeling code."""
    from transformers import modeling_rope_utils as rope_utils

    if "default" in rope_utils.ROPE_INIT_FUNCTIONS:
        return

    def _compute(config=None, device=None, seq_len=None, layer_type=None):
        if config is None:
            raise ValueError("config is required")
        rp = getattr(config, "rope_parameters", None) or {}
        base = float(rp.get("rope_theta") or getattr(config, "rope_theta", None) or 10000.0)
        partial_rotary_factor = float(getattr(config, "partial_rotary_factor", 1.0))
        head_dim = int(getattr(config, "head_dim", config.hidden_size // max(1, config.num_attention_heads)))
        dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, 1.0

    rope_utils.ROPE_INIT_FUNCTIONS["default"] = _compute


def patch_vendored_rope_class(rope_cls: type) -> None:
    """Supply default RoPE init and ``original_inv_freq`` for vendored Qwen VL classes.

    Transformers 5 stores ``rope_theta`` in ``config.rope_parameters``.
    """
    if getattr(rope_cls, "_img_eval_patched", False):
        return

    @staticmethod
    def _compute_default_rope_parameters(config, device=None, seq_len=None):
        rp = getattr(config, "rope_parameters", None) or {}
        base = rp.get("rope_theta") or getattr(config, "rope_theta", 10000.0)
        dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, 1.0

    rope_cls.compute_default_rope_parameters = _compute_default_rope_parameters
    _orig_init = rope_cls.__init__

    def _init(self, config, device=None, _orig=_orig_init):
        _orig(self, config, device=device)
        if getattr(self, "rope_type", None) == "default":
            self.rope_init_fn = type(self).compute_default_rope_parameters
        if hasattr(self, "inv_freq"):
            existing = self.__dict__.pop("original_inv_freq", None)
            if isinstance(existing, torch.nn.Parameter):
                self.__dict__["original_inv_freq"] = existing
            self.register_buffer("original_inv_freq", self.inv_freq.clone(), persistent=False)

    rope_cls.__init__ = _init
    rope_cls._img_eval_patched = True


_INIT_RECORD = "_img_eval_init_record"


def keep_init_buffers(*module_classes: type) -> None:
    """Record constructor arguments for vendored modules whose init buffers need restoring.

    Transformers 5 materializes meta-initialized buffers without recomputing non-persistent values set in
    a vendored module's ``__init__``. Use ``restore_init_buffers`` after loading.
    """
    for cls in module_classes:
        if cls.__dict__.get("_img_eval_keeps_init_args"):
            continue
        original = cls.__init__

        @functools.wraps(original)
        def __init__(self: Any, *args: Any, _cls: type = cls, _original: Any = original, **kwargs: Any) -> None:
            _original(self, *args, **kwargs)
            if type(self) is _cls:
                self.__dict__[_INIT_RECORD] = (_cls, args, kwargs)

        cls.__init__ = __init__
        cls._img_eval_keeps_init_args = True


def restore_init_buffers(model: torch.nn.Module, dtype: torch.dtype | None = None) -> int:
    """Rebuild affected modules on CPU and copy their non-persistent buffers into ``model``.

    Use the model's loading ``dtype`` to match its computed values. Return the number of buffers copied.
    """
    restored = 0
    for module in model.modules():
        record = module.__dict__.get(_INIT_RECORD)
        names = [name for name in module._non_persistent_buffers_set if module._buffers.get(name) is not None]
        if record is None or not names:
            continue
        cls, args, kwargs = record
        previous = torch.get_default_dtype()
        try:
            if dtype is not None and dtype.is_floating_point:
                torch.set_default_dtype(dtype)
            with torch.device("cpu"):
                fresh = cls(*args, **kwargs)
        finally:
            torch.set_default_dtype(previous)
        with torch.no_grad():
            for name in names:
                source, target = fresh._buffers.get(name), module._buffers[name]
                if source is not None and source.shape == target.shape:
                    target.copy_(source)
                    restored += 1
    return restored


def _install_rope_parameters_default() -> None:
    """Expose legacy RoPE fields without replacing configured ``rope_theta`` values.

    Only synthesize aliases from existing settings; an invented default base could overwrite saved RoPE parameters.
    """
    from transformers.configuration_utils import PretrainedConfig

    if getattr(PretrainedConfig, "_img_eval_rope_params", False):
        return

    _orig = PretrainedConfig.__getattribute__

    def _ga(self, key):
        if key == "rope_parameters":
            try:
                val = _orig(self, key)
            except AttributeError:
                val = None
            if val is not None:
                return val
            d = _orig(self, "__dict__")
            theta = d.get("rope_theta")
            scaling = d.get("rope_scaling") or {}
            if theta is None and not scaling:
                return None
            rope_type = scaling.get("rope_type") or scaling.get("type") or "default"
            out = {"rope_type": rope_type, **{k: v for k, v in scaling.items() if k != "type"}}
            if theta is not None:
                out["rope_theta"] = theta
            return out
        if key == "rope_theta":
            try:
                val = _orig(self, key)
                missing = False
            except AttributeError:
                val, missing = None, True
            if val is not None:
                return val
            rp = _orig(self, "__dict__").get("rope_parameters") or {}
            theta = rp.get("rope_theta")
            if theta is None and missing:
                # Preserve getattr's default for Qwen2.5-VL when rope_theta is absent.
                raise AttributeError(key)
            return theta
        return _orig(self, key)

    PretrainedConfig.__getattribute__ = _ga
    PretrainedConfig._img_eval_rope_params = True


def _install_generation_config_autoload() -> None:
    """Load generation config for vendored CausalLMs not recognized by transformers 5.

    These classes need ``model.generation_config`` for ``generate()``.
    """
    from transformers import GenerationConfig
    from transformers.modeling_utils import PreTrainedModel
    if getattr(PreTrainedModel, "_img_eval_gen_config_autoload", False):
        return
    _orig = PreTrainedModel.from_pretrained.__func__

    @classmethod
    def _from_pretrained(cls, model_path, *args, **kwargs):
        model = _orig(cls, model_path, *args, **kwargs)
        if not hasattr(model, "generation_config") or model.__dict__.get("generation_config") is None:
            try:
                gen_cfg = GenerationConfig.from_pretrained(model_path)
            except Exception:
                gen_cfg = GenerationConfig.from_model_config(model.config)
            model.generation_config = gen_cfg
        return model

    PreTrainedModel.from_pretrained = _from_pretrained
    PreTrainedModel._img_eval_gen_config_autoload = True


def _install_is_torch_fx_available_alias() -> None:
    """Restore the removed ``transformers.utils.import_utils.is_torch_fx_available`` symbol."""
    from transformers.utils import import_utils
    if hasattr(import_utils, "is_torch_fx_available"):
        return

    def _is_torch_fx_available():
        try:
            import torch.fx  # noqa: F401
            return True
        except Exception:
            return False

    import_utils.is_torch_fx_available = _is_torch_fx_available


def _install_rope_scaling_setter_preserves_params() -> None:
    """Preserve RoPE parameters when legacy code assigns ``rope_scaling = None``.

    Transformers 5 treats ``rope_scaling`` as a view of ``rope_parameters``. Return ``None`` for default-only
    scaling, as legacy validators expect, and ignore empty assignments when parameters exist.
    """
    from transformers.configuration_utils import PretrainedConfig
    if getattr(PretrainedConfig, "_img_eval_rope_scaling_safe_setter", False):
        return
    owner = next(cls for cls in PretrainedConfig.__mro__ if "rope_scaling" in cls.__dict__)
    prop = owner.__dict__["rope_scaling"]
    orig_fset = prop.fset

    def _safe_get(self):
        rp = getattr(self, "rope_parameters", None)
        if not isinstance(rp, dict):
            return rp
        if rp.get("rope_type", "default") == "default" and set(rp.keys()) <= {"rope_type", "rope_theta"}:
            return None
        return rp

    def _safe_set(self, value):
        if not value and getattr(self, "rope_parameters", None):
            return
        orig_fset(self, value)

    setattr(owner, "rope_scaling", property(_safe_get, _safe_set, prop.fdel))
    PretrainedConfig._img_eval_rope_scaling_safe_setter = True


def _install_set_token_in_kwargs_alias() -> None:
    """Backfill the removed ``PretrainedConfig._set_token_in_kwargs`` classmethod."""
    from transformers.configuration_utils import PretrainedConfig

    if hasattr(PretrainedConfig, "_set_token_in_kwargs"):
        return

    @classmethod
    def _set_token_in_kwargs(cls, kwargs, token=None):
        if token is None:
            token = kwargs.pop("token", None) or kwargs.pop("use_auth_token", None)
        if token is not None:
            kwargs["token"] = token
        return token

    PretrainedConfig._set_token_in_kwargs = _set_token_in_kwargs


def _install_video_input_alias() -> None:
    """Re-expose ``transformers.image_utils.VideoInput`` (moved to ``video_utils`` in 5.x)."""
    from transformers import image_utils, video_utils

    if not hasattr(image_utils, "VideoInput"):
        image_utils.VideoInput = video_utils.VideoInput


def _install_qwen2_docstring_aliases() -> None:
    """Stub the removed ``QWEN2_START_DOCSTRING`` / ``QWEN2_INPUTS_DOCSTRING`` constants."""
    from transformers.models.qwen2 import modeling_qwen2

    if not hasattr(modeling_qwen2, "QWEN2_START_DOCSTRING"):
        modeling_qwen2.QWEN2_START_DOCSTRING = ""
    if not hasattr(modeling_qwen2, "QWEN2_INPUTS_DOCSTRING"):
        modeling_qwen2.QWEN2_INPUTS_DOCSTRING = ""


def _install_dynamic_cache_legacy_aliases() -> None:
    """Restore ``DynamicCache.{to,from}_legacy_cache``, ``seen_tokens`` and ``get_usable_length``."""
    from transformers.cache_utils import DynamicCache as _DC

    if not hasattr(_DC, "to_legacy_cache"):
        def _to_legacy_cache(self):
            # As in transformers 4: one (keys, values) pair per layer. Transformers 5 keeps them on `layers`.
            return tuple((layer.keys, layer.values) for layer in self.layers)
        _DC.to_legacy_cache = _to_legacy_cache

    if not hasattr(_DC, "from_legacy_cache"):
        @classmethod
        def _from_legacy_cache(cls, past_key_values=None):
            cache = cls()
            if past_key_values is None:
                return cache
            for layer_idx, kv in enumerate(past_key_values):
                if kv is None:
                    continue
                k, v = kv
                cache.update(k, v, layer_idx)
            return cache
        _DC.from_legacy_cache = _from_legacy_cache

    if not hasattr(_DC, "seen_tokens"):
        _DC.seen_tokens = property(lambda self: self.get_seq_length())

    if not hasattr(_DC, "get_usable_length"):
        def _get_usable_length(self, new_seq_length=None, layer_idx=0):
            return self.get_seq_length(layer_idx)
        _DC.get_usable_length = _get_usable_length


_QWEN25VL_TEXT_CONFIG_ALIASES = (
    "hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "intermediate_size", "max_position_embeddings",
    "head_dim", "rms_norm_eps", "rope_theta", "rope_parameters", "rope_scaling",
    "tie_word_embeddings", "use_sliding_window", "sliding_window", "max_window_layers",
)


def _install_qwen25vl_text_config_aliases() -> None:
    """Backfill top-level attrs on ``Qwen2_5_VLConfig`` and ``Qwen2VLConfig`` from nested ``text_config``."""
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
    from transformers.models.qwen2_vl.configuration_qwen2_vl import Qwen2VLConfig

    for config_cls in (Qwen2_5_VLConfig, Qwen2VLConfig):
        if not config_cls.__dict__.get("_img_eval_text_config_aliases", False):
            _alias_text_config(config_cls)


def _alias_text_config(config_cls: type) -> None:
    _orig = config_cls.__getattribute__
    _alias = set(_QWEN25VL_TEXT_CONFIG_ALIASES)

    def _ga(self, key):
        try:
            return _orig(self, key)
        except AttributeError:
            if key in _alias:
                tc = _orig(self, "__dict__").get("text_config")
                if tc is not None and hasattr(tc, key):
                    return getattr(tc, key)
            raise

    config_cls.__getattribute__ = _ga
    config_cls._img_eval_text_config_aliases = True


def _install_clip_text_model_alias() -> None:
    """Add a ``text_model`` self-reference on ``CLIPTextModel`` for legacy diffusers loaders."""
    from transformers import CLIPTextModel

    if getattr(CLIPTextModel, "_img_eval_text_model_alias", False):
        return
    CLIPTextModel.text_model = property(lambda self: self)
    CLIPTextModel._img_eval_text_model_alias = True


def _install_tied_weights_keys_list_coercion() -> None:
    """Coerce legacy list ``_tied_weights_keys`` to dict at access time."""
    from transformers.modeling_utils import PreTrainedModel

    if getattr(PreTrainedModel, "_img_eval_tied_keys_coercion", False):
        return

    _orig = PreTrainedModel.get_expanded_tied_weights_keys

    def _wrapped(self, all_submodels: bool = False):
        tied = getattr(self, "_tied_weights_keys", None)
        if isinstance(tied, (list, tuple)):
            target = "model.embed_tokens.weight"
            for cand in ("model.embed_tokens.weight", "embed_tokens.weight"):
                try:
                    if any(n == cand for n, _ in self.named_parameters(remove_duplicate=False)):
                        target = cand
                        break
                except Exception:
                    pass
            self._tied_weights_keys = {str(k): target for k in tied if k != target}
        return _orig(self, all_submodels=all_submodels)

    PreTrainedModel.get_expanded_tied_weights_keys = _wrapped
    PreTrainedModel._img_eval_tied_keys_coercion = True


def _install_all_tied_weights_keys_default() -> None:
    """Default empty ``all_tied_weights_keys`` for models that bypass ``post_init``."""
    from transformers.modeling_utils import PreTrainedModel

    if getattr(PreTrainedModel, "_img_eval_all_tied_keys_default", False):
        return

    _orig = PreTrainedModel.__getattribute__

    def _ga(self, key):
        try:
            return _orig(self, key)
        except AttributeError:
            if key == "all_tied_weights_keys":
                return {}
            raise

    PreTrainedModel.__getattribute__ = _ga
    PreTrainedModel._img_eval_all_tied_keys_default = True


def _install_additional_special_tokens_alias() -> None:
    """Re-expose ``additional_special_tokens`` on ``PreTrainedTokenizerBase``, for reading and assigning."""
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    if getattr(PreTrainedTokenizerBase, "_img_eval_addl_specials", False):
        return

    assigned = "_img_eval_additional_special_tokens"

    def _get(self):
        if self.__dict__.get(assigned) is not None:
            return list(self.__dict__[assigned])
        try:
            stm = self.special_tokens_map
        except Exception:
            stm = None
        if isinstance(stm, dict):
            v = stm.get("additional_special_tokens")
            if v:
                return list(v) if not isinstance(v, str) else [v]
        try:
            added = self.added_tokens_decoder
        except Exception:
            return []
        standard = set()
        for slot in ("bos_token", "eos_token", "pad_token", "unk_token", "cls_token", "sep_token", "mask_token"):
            tok = getattr(self, slot, None)
            if tok is not None:
                standard.add(str(tok))
        return [
            getattr(tok, "content", str(tok))
            for _, tok in sorted((added or {}).items())
            if getattr(tok, "content", str(tok)) not in standard
        ]

    def _set(self, value):
        # Transformers 5 calls these tokens `extra_special_tokens`; assigning makes them special, as in transformers 4.
        tokens = [] if value is None else list(value)
        self.extra_special_tokens = tokens
        self.__dict__[assigned] = [getattr(token, "content", str(token)) for token in tokens]

    PreTrainedTokenizerBase.additional_special_tokens = property(_get, _set)
    PreTrainedTokenizerBase._img_eval_addl_specials = True


def _install_pretrained_config_mutable_defaults() -> None:
    """Rewrite mutable class-level defaults to default_factory so dataclass wrapping accepts them."""
    import dataclasses as _dc

    import transformers.configuration_utils as _cu

    if getattr(_cu, "_img_eval_mutable_default_shim", False):
        return

    _orig_dataclass = _cu.dataclass
    _MUTABLE_TYPES = (dict, list, set)

    def _make_factory(value):
        def _factory():
            return type(value)(value)
        return _factory

    def _safe_dataclass(cls=None, /, **kwargs):
        def _wrap(c):
            anns = getattr(c, "__annotations__", {}) or {}
            for name in list(anns):
                val = c.__dict__.get(name, _dc.MISSING)
                if isinstance(val, _MUTABLE_TYPES):
                    setattr(c, name, _dc.field(default_factory=_make_factory(val)))
            return _orig_dataclass(c, **kwargs)

        if cls is None:
            return _wrap
        return _wrap(cls)

    _cu.dataclass = _safe_dataclass
    _cu._img_eval_mutable_default_shim = True


def install_all() -> dict[str, bool]:
    """Install every transformers 5.x compat shim; return per-shim success status."""
    shims = (
        ("rope_theta_alias", _install_rope_theta_alias),
        ("rope_default_init", _install_rope_default_init),
        ("rope_parameters_default", _install_rope_parameters_default),
        ("qwen2_docstring_aliases", _install_qwen2_docstring_aliases),
        ("video_input_alias", _install_video_input_alias),
        ("set_token_in_kwargs_alias", _install_set_token_in_kwargs_alias),
        ("dynamic_cache_legacy_aliases", _install_dynamic_cache_legacy_aliases),
        ("qwen25vl_text_config_aliases", _install_qwen25vl_text_config_aliases),
        ("clip_text_model_alias", _install_clip_text_model_alias),
        ("tied_weights_keys_list_coercion", _install_tied_weights_keys_list_coercion),
        ("all_tied_weights_keys_default", _install_all_tied_weights_keys_default),
        ("additional_special_tokens_alias", _install_additional_special_tokens_alias),
        ("pretrained_config_mutable_defaults", _install_pretrained_config_mutable_defaults),
        ("rope_scaling_setter_preserves_params", _install_rope_scaling_setter_preserves_params),
        ("is_torch_fx_available_alias", _install_is_torch_fx_available_alias),
        ("generation_config_autoload", _install_generation_config_autoload),
    )
    status: dict[str, bool] = {}
    for name, fn in shims:
        try:
            fn()
            status[name] = True
        except Exception as exc:
            logger.warning("transformers compat shim '%s' failed: %s", name, exc)
            status[name] = False
    return status
