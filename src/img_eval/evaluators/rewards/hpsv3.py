"""HPSv3 reward model."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from PIL import Image

from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model

if TYPE_CHECKING:
    from img_eval.config import RewardConfig
    from img_eval.evaluators.backends.base import BaseBackend


def _make_legacy_trainer_placeholder(symbol_name: str) -> type:
    class _LegacyTrainerPlaceholder:
        """Placeholder for removed transformers trainer symbol."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                f"transformers.trainer.{symbol_name} is unavailable in this transformers version. "
                "This placeholder should never be used at reward inference runtime."
            )

    _LegacyTrainerPlaceholder.__name__ = symbol_name
    return _LegacyTrainerPlaceholder


def _patch_transformers_trainer_for_hpsv3() -> None:
    trainer_module = importlib.import_module("transformers.trainer")
    trainer_pt_utils = importlib.import_module("transformers.trainer_pt_utils")

    if not hasattr(trainer_module, "nested_concat") and hasattr(trainer_pt_utils, "nested_concat"):
        setattr(trainer_module, "nested_concat", getattr(trainer_pt_utils, "nested_concat"))

    for symbol_name in ("DistributedTensorGatherer", "SequentialDistributedSampler"):
        if hasattr(trainer_module, symbol_name):
            continue
        setattr(trainer_module, symbol_name, _make_legacy_trainer_placeholder(symbol_name))


def _patch_trl_for_hpsv3() -> None:
    """Restore TRL helpers imported by hpsv3.train but absent from TRL 1.x.

    HPSv3 uses them for quantized loading, not reward inference.
    """
    trl = importlib.import_module("trl")
    if not hasattr(trl, "get_quantization_config"):
        trl_utils = importlib.import_module("trl.trainer.utils")
        if hasattr(trl_utils, "get_quantization_config"):
            setattr(trl, "get_quantization_config", trl_utils.get_quantization_config)
        else:
            setattr(trl, "get_quantization_config", lambda model_args: None)
    if not hasattr(trl, "get_kbit_device_map"):
        def _kbit_device_map() -> dict[str, int] | None:
            return {"": torch.cuda.current_device()} if torch.cuda.is_available() else None

        setattr(trl, "get_kbit_device_map", _kbit_device_map)


def _patch_hpsv3_model() -> None:
    """Put HPSv3's ``use_cache`` on the Qwen2-VL config instead of passing it to the model constructor.

    Transformers 5.x routes this option to ``__init__``, which rejects it.
    """
    trainer = importlib.import_module("hpsv3.model.qwen2vl_trainer")
    model_cls = trainer.Qwen2VLRewardModelBT
    if getattr(model_cls, "_img_eval_patched", False):
        return
    original = model_cls.from_pretrained.__func__

    def from_pretrained(cls: type, *args: Any, **kwargs: Any) -> Any:
        use_cache = kwargs.pop("use_cache", None)
        model = original(cls, *args, **kwargs)
        if use_cache is not None:
            for config in (model.config, getattr(model.config, "text_config", None)):
                if config is not None:
                    config.use_cache = use_cache
        return model

    model_cls.from_pretrained = classmethod(from_pretrained)
    original_forward = model_cls.forward

    def forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        # transformers 5 processors add mm_token_type_ids; hpsv3's forward (copied from transformers 4) has no such
        # argument, and its vision calls expect the 4.x API: visual.get_dtype() and a tensor back from visual(...).
        kwargs.pop("mm_token_type_ids", None)
        visual = self.model.visual
        restore = {name: visual.__dict__[name] for name in ("forward", "get_dtype") if name in visual.__dict__}
        if not hasattr(visual, "get_dtype"):
            visual.get_dtype = lambda: next(visual.parameters()).dtype
        vision_forward = type(visual).forward

        def tensor_forward(*a: Any, **kw: Any) -> Any:
            out = vision_forward(visual, *a, **kw)
            return out.pooler_output if hasattr(out, "pooler_output") else out

        visual.forward = tensor_forward
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            for name in ("forward", "get_dtype"):
                visual.__dict__.pop(name, None)
            visual.__dict__.update(restore)

    model_cls.forward = forward
    if not hasattr(model_cls, "visual"):  # transformers 5 keeps the vision tower only at model.visual
        model_cls.visual = property(lambda self: self.model.visual)
    model_cls._img_eval_patched = True


def ensure_hpsv3_import_compatibility() -> None:
    """Patch legacy trainer / trl symbols and verify hpsv3 importability."""
    from img_eval.models._transformers5_compat import _install_qwen25vl_text_config_aliases

    _patch_transformers_trainer_for_hpsv3()
    _patch_trl_for_hpsv3()
    # hpsv3's reward head reads config.hidden_size, which transformers 5 keeps in Qwen2VLConfig.text_config.
    _install_qwen25vl_text_config_aliases()
    importlib.import_module("hpsv3")
    _patch_hpsv3_model()


def _normalize_chunk_rewards(raw_rewards: Any, expected: int, score_index: int) -> list[float]:
    if expected <= 0:
        return []

    rewards = torch.as_tensor(raw_rewards, dtype=torch.float32)
    if rewards.ndim == 0:
        return [float(rewards.item()) for _ in range(expected)]

    if rewards.ndim == 1:
        values = rewards.reshape(-1)
        if values.numel() >= expected:
            return [float(value) for value in values[:expected].tolist()]
        if values.numel() == 0:
            return [0.0 for _ in range(expected)]
        repeated = values.repeat((expected + values.numel() - 1) // values.numel())
        return [float(value) for value in repeated[:expected].tolist()]

    matrix = rewards.reshape(expected, -1)
    column_index = score_index
    if matrix.shape[1] <= 0:
        return [0.0 for _ in range(expected)]
    if column_index < 0:
        column_index += matrix.shape[1]
    column_index = max(0, min(column_index, matrix.shape[1] - 1))
    return [float(value) for value in matrix[:, column_index].tolist()]


@register_reward_model("hpsv3", supported_inference_backends=("accelerate",))
class HPSv3RewardModel(BaseRewardModel):
    """Prompt-image alignment scorer powered by official HPSv3 inferencer."""

    required_packages = ("hpsv3",)
    install_command = 'python -m pip install -e ".[reward-hpsv3]"'

    def __init__(
        self,
        device: str = "auto",
        batch_size: int = 2,
        config_path: str | None = None,
        checkpoint_path: str | None = None,
        differentiable: bool = False,
        score_index: int = 0,
    ) -> None:
        self.device = self._resolve_device(device)
        self.batch_size = max(1, int(batch_size))
        self.score_index = int(score_index)

        inferencer_kwargs = {
            "device": self.device,
            "differentiable": bool(differentiable),
        }
        if config_path is not None:
            inferencer_kwargs["config_path"] = str(Path(config_path).expanduser())
        if checkpoint_path is not None:
            inferencer_kwargs["checkpoint_path"] = str(Path(checkpoint_path).expanduser())
        ensure_hpsv3_import_compatibility()
        self._inferencer = importlib.import_module("hpsv3").HPSv3RewardInferencer(**inferencer_kwargs)

    @classmethod
    def from_config(cls, cfg: RewardConfig, backend: BaseBackend) -> HPSv3RewardModel:
        kwargs = cfg.backend_kwargs
        return cls(
            device=str(kwargs.get("device", cfg.device)),
            batch_size=int(kwargs.get("batch_size", cfg.batch_size)),
            config_path=(str(kwargs["config_path"]) if kwargs.get("config_path") is not None else None),
            checkpoint_path=(str(kwargs["checkpoint_path"]) if kwargs.get("checkpoint_path") is not None else None),
            differentiable=bool(kwargs.get("differentiable", False)),
            score_index=int(kwargs.get("score_index", 0)),
        )

    def score(self, prompts: list[str], images: list[Image.Image]) -> list[float]:
        scores = []
        with torch.inference_mode():
            for start_idx in range(0, len(prompts), self.batch_size):
                end_idx = start_idx + self.batch_size
                chunk_prompts = [str(prompt) for prompt in prompts[start_idx:end_idx]]
                chunk_images = [image.convert("RGB") for image in images[start_idx:end_idx]]
                chunk_rewards = self._inferencer.reward(chunk_images, chunk_prompts)
                scores.extend(
                    _normalize_chunk_rewards(
                        chunk_rewards,
                        len(chunk_prompts),
                        self.score_index,
                    )
                )
        return scores
