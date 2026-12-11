"""ImageReward reward model."""

from __future__ import annotations

import importlib
import warnings
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import transformers.modeling_utils as transformers_modeling_utils
from PIL import Image

from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model

if TYPE_CHECKING:
    from img_eval.config import RewardConfig
    from img_eval.evaluators.backends.base import BaseBackend

_PKG_RESOURCES_DEPRECATION_WARNING = r"pkg_resources is deprecated as an API.*"


def _patch_transformers_modeling_utils() -> None:
    def _resolve_transformers_symbol(name: str) -> Any | None:
        for module_name in ("transformers.modeling_utils", "transformers.pytorch_utils"):
            try:
                module = importlib.import_module(module_name)
            except Exception:
                continue
            symbol = getattr(module, name, None)
            if symbol is not None:
                return symbol
        return None

    def _fallback_find_pruneable_heads_and_indices(
        heads: set[int] | list[int] | tuple[int, ...],
        n_heads: int,
        head_size: int,
        already_pruned_heads: set[int],
    ) -> tuple[set[int], torch.Tensor]:
        remaining_heads = {int(head) for head in heads} - {int(head) for head in already_pruned_heads}
        mask = torch.ones((n_heads, head_size), dtype=torch.bool)
        for head in remaining_heads:
            head_index = head - sum(1 for pruned_head in already_pruned_heads if pruned_head < head)
            if 0 <= head_index < n_heads:
                mask[head_index] = False

        index = torch.arange(n_heads * head_size, dtype=torch.long)[mask.reshape(-1)]
        return remaining_heads, index

    if not hasattr(transformers_modeling_utils, "apply_chunking_to_forward"):
        apply_chunking = _resolve_transformers_symbol("apply_chunking_to_forward")
        if apply_chunking is None:
            raise ImportError("transformers symbol apply_chunking_to_forward is unavailable")
        setattr(transformers_modeling_utils, "apply_chunking_to_forward", apply_chunking)

    if not hasattr(transformers_modeling_utils, "find_pruneable_heads_and_indices"):
        find_pruneable = _resolve_transformers_symbol("find_pruneable_heads_and_indices")
        setattr(
            transformers_modeling_utils,
            "find_pruneable_heads_and_indices",
            find_pruneable if find_pruneable is not None else _fallback_find_pruneable_heads_and_indices,
        )

    if not hasattr(transformers_modeling_utils, "prune_linear_layer"):
        prune_linear = _resolve_transformers_symbol("prune_linear_layer")
        if prune_linear is None:
            raise ImportError("transformers symbol prune_linear_layer is unavailable")
        setattr(transformers_modeling_utils, "prune_linear_layer", prune_linear)


def _patch_transformers_tokenizer_additional_aliases() -> None:
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    sentinel = "_img_eval_additional_special_tokens_alias_patch"
    if bool(getattr(PreTrainedTokenizerBase, sentinel, False)):
        return

    original_getattr = PreTrainedTokenizerBase.__getattr__

    def _patched_getattr(self: Any, key: str) -> Any:
        if key == "additional_special_tokens":
            return getattr(self, "extra_special_tokens")
        if key == "additional_special_tokens_ids":
            return getattr(self, "extra_special_tokens_ids")
        return original_getattr(self, key)

    setattr(PreTrainedTokenizerBase, "__getattr__", _patched_getattr)
    setattr(PreTrainedTokenizerBase, sentinel, True)


def _patch_imagereward_blip_init_weights() -> None:
    med_module = importlib.import_module("ImageReward.models.BLIP.med")
    bert_pretrained_model_type = getattr(med_module, "BertPreTrainedModel", None)
    if bert_pretrained_model_type is None:
        return

    if not hasattr(bert_pretrained_model_type, "get_head_mask"):

        def _get_head_mask(
            self: Any,
            head_mask: torch.Tensor | None,
            num_hidden_layers: int,
            is_attention_chunked: bool = False,
        ):
            if head_mask is None:
                return [None] * num_hidden_layers

            if head_mask.dim() == 1:
                converted = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                converted = converted.expand(num_hidden_layers, -1, -1, -1, -1)
            elif head_mask.dim() == 2:
                converted = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            else:
                shape = tuple(head_mask.shape)
                raise ValueError(f"head_mask must have dimension 1 or 2, got dim={head_mask.dim()} for shape={shape}")

            converted = converted.to(dtype=getattr(self, "dtype", torch.float32))
            if is_attention_chunked:
                converted = converted.unsqueeze(-1)
            return converted

        setattr(bert_pretrained_model_type, "get_head_mask", _get_head_mask)

    if not hasattr(bert_pretrained_model_type, "invert_attention_mask"):
        # BLIP's cross-attention calls invert_attention_mask, absent from transformers 5.x ModuleUtilsMixin.
        def _invert_attention_mask(self: Any, encoder_attention_mask: torch.Tensor) -> torch.Tensor:
            if encoder_attention_mask.dim() == 3:
                extended = encoder_attention_mask[:, None, :, :]
            else:
                extended = encoder_attention_mask[:, None, None, :]
            dtype = getattr(self, "dtype", torch.float32)
            return (1.0 - extended.to(dtype=dtype)) * torch.finfo(dtype).min

        setattr(bert_pretrained_model_type, "invert_attention_mask", _invert_attention_mask)

    sentinel = "_img_eval_init_weights_patch"
    if bool(getattr(bert_pretrained_model_type, sentinel, False)):
        return

    original_init_weights = bert_pretrained_model_type.init_weights

    def _patched_init_weights(self: Any) -> Any:
        if not hasattr(self, "all_tied_weights_keys"):
            expanded_mapping: dict[str, str] = {}
            get_expanded_tied_weights_keys = getattr(self, "get_expanded_tied_weights_keys", None)
            if callable(get_expanded_tied_weights_keys):
                try:
                    expanded = get_expanded_tied_weights_keys(all_submodels=False)
                    if isinstance(expanded, dict):
                        expanded_mapping = dict(expanded)
                except Exception:
                    expanded_mapping = {}
            setattr(self, "all_tied_weights_keys", expanded_mapping)
        return original_init_weights(self)

    setattr(bert_pretrained_model_type, "init_weights", _patched_init_weights)
    setattr(bert_pretrained_model_type, sentinel, True)


def ensure_imagereward_import_compatibility() -> None:
    """Patch legacy transformers symbols and verify ImageReward importability."""
    _patch_transformers_modeling_utils()
    _patch_transformers_tokenizer_additional_aliases()
    import ImageReward  # noqa: F401

    _patch_imagereward_blip_init_weights()


def _load_imagereward_model(device: str, download_root: str | None) -> Any:
    ensure_imagereward_import_compatibility()
    import ImageReward

    load_kwargs: dict[str, Any] = {"device": device}
    if download_root is not None:
        load_kwargs["download_root"] = str(Path(download_root).expanduser())

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_PKG_RESOURCES_DEPRECATION_WARNING, category=UserWarning)
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):  # ImageReward.load prints its progress
            return ImageReward.load("ImageReward-v1.0", **load_kwargs).eval()


def _normalize_rewards(raw_rewards: Any, expected: int) -> list[float]:
    tensor = torch.as_tensor(raw_rewards, dtype=torch.float32).reshape(-1)
    if expected <= 0:
        return []
    if tensor.numel() >= expected:
        return [float(value) for value in tensor[:expected].tolist()]
    padded = tensor.tolist() + [0.0] * (expected - tensor.numel())
    return [float(value) for value in padded]


@register_reward_model("imagereward", supported_inference_backends=("accelerate",))
class ImageRewardModel(BaseRewardModel):
    """Prompt-image alignment scorer powered by ImageReward-v1.0."""

    required_packages = ("ImageReward", "fairscale", "clip")
    install_command = (
        'python -m pip install -e ".[reward-imagereward]" && python -m pip install image-reward==1.5 --no-deps'
    )

    def __init__(
        self,
        device: str = "auto",
        dtype: str = "float32",
        download_root: str | None = None,
    ) -> None:
        self.device = self._resolve_device(device)
        self.dtype = str(dtype).strip()
        self.download_root = download_root

        model = _load_imagereward_model(device=self.device, download_root=self.download_root)

        torch_dtype = self._DTYPE_MAP.get(self.dtype)
        if torch_dtype is not None:
            model = model.to(dtype=torch_dtype)
        model.requires_grad_(False)
        self._model = model

    @classmethod
    def from_config(cls, cfg: RewardConfig, backend: BaseBackend) -> ImageRewardModel:
        kwargs = cfg.backend_kwargs
        download_root = kwargs.get("download_root", cfg.download_root)
        return cls(
            device=str(kwargs.get("device", cfg.device)),
            dtype=str(kwargs.get("dtype", cfg.dtype)),
            download_root=(str(download_root) if download_root is not None else None),
        )

    def score(self, prompts: list[str], images: list[Image.Image]) -> list[float]:
        # ImageReward scores one image per call: there is no batch size to set.
        scores = []
        with torch.no_grad():
            for prompt, image in zip(prompts, images, strict=True):
                reward = self._model.score(str(prompt), image.convert("RGB"))
                scores.extend(_normalize_rewards(reward, 1))
        return scores
