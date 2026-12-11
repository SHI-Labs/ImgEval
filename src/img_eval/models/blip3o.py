"""BLIP3-o (Salesforce) — Qwen2.5-VL backbone + custom diffusion decoder.

Requires `JiuhaiChen/BLIP3o` (main branch) cloned to ``repo_path``.
"""

from __future__ import annotations

import logging
import os
import sys
import types
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model

logger = logging.getLogger(__name__)


# smart_tokenizer_and_embedding_resize below is the function of blip3o/train/train.py in
# https://github.com/JiuhaiChen/BLIP3o (branch main), a shortened form of the function of that name in train.py of
# https://github.com/tatsu-lab/stanford_alpaca (Apache-2.0): Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi
# Zhang, Yann Dubois, Xuechen Li. The pipeline call in BLIP3oModel.__init__ and the prompt format follow inference.py
# of the BLIP3o repository, which has no license file.
def _stub_train_module() -> None:
    if "blip3o.train.train" in sys.modules:
        return
    stub = types.ModuleType("blip3o.train.train")

    def smart_tokenizer_and_embedding_resize(special_tokens_dict, tokenizer, model):
        num_new = tokenizer.add_special_tokens(special_tokens_dict)
        model.resize_token_embeddings(len(tokenizer))
        if num_new > 0:
            emb = model.get_input_embeddings().weight.data
            emb[-num_new:] = emb[:-num_new].mean(dim=0, keepdim=True)

    stub.smart_tokenizer_and_embedding_resize = smart_tokenizer_and_embedding_resize
    sys.modules["blip3o.train.train"] = stub
    sys.modules.setdefault("blip3o.train", types.ModuleType("blip3o.train"))


def _resolve_model_path(model_path: str) -> str:
    if os.path.isdir(model_path):
        return model_path
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=model_path)


def _stub_modeling_emu(model_cls: type) -> None:
    name = "transformers_modules.multimodal_encoder.modeling_emu"
    if name in sys.modules:
        return
    from diffusers.models.modeling_utils import ModelMixin
    from transformers import PreTrainedModel

    leaf = types.ModuleType(name)
    leaf.EmuForCausalLM = model_cls
    leaf.PreTrainedModel = PreTrainedModel
    leaf.ModelMixin = ModelMixin
    sys.modules.setdefault("transformers_modules", types.ModuleType("transformers_modules"))
    sys.modules.setdefault(
        "transformers_modules.multimodal_encoder",
        types.ModuleType("transformers_modules.multimodal_encoder"),
    )
    sys.modules[name] = leaf


def _patch_lumina_gc() -> None:
    from blip3o.model.lumina_nextdit2d import LuminaNextDiT2DModel  # type: ignore
    if getattr(LuminaNextDiT2DModel, "_img_eval_gc", False):
        return

    def _set_gc(self, *args, **kwargs):
        enable = kwargs.pop("enable", kwargs.pop("value", None))
        if enable is None and args:
            for a in args:
                if isinstance(a, bool):
                    enable = a
                    break
        enable = True if enable is None else bool(enable)
        for m in self.modules():
            if hasattr(m, "gradient_checkpointing"):
                m.gradient_checkpointing = enable

    LuminaNextDiT2DModel._set_gradient_checkpointing = _set_gc
    LuminaNextDiT2DModel._img_eval_gc = True


def _patch_lumina_ffn_dim() -> None:
    from blip3o.model.lumina_nextdit2d import LuminaNextDiTBlock  # type: ignore
    from diffusers.models.attention import LuminaFeedForward
    if getattr(LuminaNextDiTBlock, "_img_eval_ffn", False):
        return

    _orig_init = LuminaNextDiTBlock.__init__

    def _init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)
        ff = getattr(self, "feed_forward", None)
        if ff is None or not hasattr(ff, "linear_1"):
            return
        dim = ff.linear_1.in_features
        multiple_of = 256
        correct = multiple_of * ((int(4 * 2 * dim / 3) + multiple_of - 1) // multiple_of)
        if ff.linear_1.out_features == correct:
            return
        new_ff = LuminaFeedForward(dim=dim, inner_dim=int(4 * 2 * dim / 3),
                                    multiple_of=multiple_of, ffn_dim_multiplier=None)
        self.feed_forward = new_ff.to(device=ff.linear_1.weight.device, dtype=ff.linear_1.weight.dtype)

    LuminaNextDiTBlock.__init__ = _init
    LuminaNextDiTBlock._img_eval_ffn = True


def _patch_embed_tokens() -> None:
    from blip3o.model.language_model.blip3o_qwen_inference import blip3oQwenModel  # type: ignore
    if getattr(blip3oQwenModel, "_img_eval_embed", False):
        return

    def _get_input_embeddings(self):
        lm = self._modules.get("language_model")
        if lm is not None and hasattr(lm, "embed_tokens"):
            return lm.embed_tokens
        et = self._modules.get("embed_tokens")
        if et is not None:
            return et
        raise NotImplementedError

    blip3oQwenModel.get_input_embeddings = _get_input_embeddings
    blip3oQwenModel.embed_tokens = property(lambda self: self.get_input_embeddings())
    blip3oQwenModel._img_eval_embed = True


def _patch_nextdit_freqs() -> None:
    from blip3o.model.nextdit_crossattn import NextDiTCrossAttn  # type: ignore
    from diffusers.models.embeddings import get_2d_rotary_pos_embed_lumina
    if getattr(NextDiTCrossAttn, "_img_eval_freqs", False):
        return

    _orig_init = NextDiTCrossAttn.__init__
    _orig_fwd = NextDiTCrossAttn.forward

    def _rebuild(self):
        fc = getattr(self, "freqs_cis", None)
        if fc is None or (hasattr(fc, "device") and fc.device.type == "meta"):
            head_dim = self.config.dim // self.config.n_heads
            self.freqs_cis = get_2d_rotary_pos_embed_lumina(head_dim, 384, 384)

    def _init(self, config):
        _orig_init(self, config)
        _rebuild(self)

    def _fwd(self, x, timestep, z_latents, **kwargs):
        _rebuild(self)
        return _orig_fwd(self, x, timestep, z_latents, **kwargs)

    NextDiTCrossAttn.__init__ = _init
    NextDiTCrossAttn.forward = _fwd
    NextDiTCrossAttn._img_eval_freqs = True


def _install_blip3o_patches() -> None:
    _patch_lumina_gc()
    _patch_lumina_ffn_dim()
    _patch_nextdit_freqs()
    _patch_embed_tokens()


# BLIP3o stores Qwen2.5-VL weights under model.*; transformers 5 expects model.language_model.*.
# Map these keys so the language model loads trained weights and responds to prompts.
_BLIP3O_KEY_MAPPING = {
    r"^model\.layers\.": "model.language_model.layers.",
    r"^model\.embed_tokens\.": "model.language_model.embed_tokens.",
    r"^model\.norm\.": "model.language_model.norm.",
}


def _format_prompt(prompt: str, conv_templates) -> list[str]:
    raw = f"Please generate image based on the following caption: {prompt}"
    conv = conv_templates["qwen"].copy()
    conv.append_message(conv.roles[0], raw)
    conv.append_message(conv.roles[1], None)
    return [conv.get_prompt()]


@register_image_model("blip3o")
class BLIP3oModel(BaseImageModel):
    """BLIP3o-Model-{4B,8B} adapter (T2I only)."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        repo_path: str,
        device: str = "auto",
        dtype: str = "bfloat16",
        guidance_scale: float = 3.0,
        trust_remote_code: bool = False,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        self._setup_distributed(device)

        from img_eval.models._transformers5_compat import install_all
        install_all()

        repo_dir = Path(repo_path).expanduser().resolve()
        if not repo_dir.is_dir():
            raise ValueError(
                f"blip3o.repo_path must be an existing directory: {repo_dir}. "
                "Setup: git clone -b main https://github.com/JiuhaiChen/BLIP3o to this path."
            )
        from img_eval.models._repo_path import inject_repo_path
        inject_repo_path("blip3o", repo_dir)

        _stub_train_module()
        _install_blip3o_patches()

        from blip3o.constants import (  # type: ignore
            DEFAULT_IM_END_TOKEN,
            DEFAULT_IM_START_TOKEN,
            DEFAULT_IMAGE_PATCH_TOKEN,
        )
        from blip3o.conversation import conv_templates  # type: ignore
        from blip3o.model import blip3oQwenForInferenceLM  # type: ignore
        from transformers import AutoTokenizer

        torch_dtype = self._DTYPE_MAP.get(dtype, torch.bfloat16)
        local_path = _resolve_model_path(model_path)

        tokenizer = AutoTokenizer.from_pretrained(local_path, use_fast=False)
        model = blip3oQwenForInferenceLM.from_pretrained(
            local_path,
            low_cpu_mem_usage=True,
            dtype=torch_dtype,
            ignore_mismatched_sizes=True,
            key_mapping=_BLIP3O_KEY_MAPPING,
        ).to(self.device)

        if getattr(model.config, "mm_use_im_patch_token", True):
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if getattr(model.config, "mm_use_im_start_end", False):
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))

        diffusion_dir = Path(local_path) / "diffusion-decoder"
        if not diffusion_dir.is_dir():
            raise ValueError(f"Missing diffusion-decoder subdir: {diffusion_dir}")

        _stub_modeling_emu(type(model))

        from diffusers import DiffusionPipeline
        if trust_remote_code:
            logger.warning(
                "trust_remote_code=True for blip3o (custom_pipeline=pipeline_llava_gen from %s)",
                diffusion_dir,
            )
        pipe = DiffusionPipeline.from_pretrained(
            str(diffusion_dir),
            custom_pipeline="pipeline_llava_gen",
            dtype=torch_dtype,
            use_safetensors=True,
            variant="bf16",
            multimodal_encoder=model,
            tokenizer=tokenizer,
            safety_checker=None,
            trust_remote_code=trust_remote_code,
        )
        pipe.vae.to(self.device)
        pipe.unet.to(self.device)

        self._tokenizer = tokenizer
        self._model = model
        self._pipe = pipe
        self._conv_templates = conv_templates
        self.guidance_scale = float(guidance_scale)
        self.gen_kwargs = dict(diffusers_kwargs or {})

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if any(r.conditioning_images for r in requests):
            raise ValueError("blip3o does not support image editing")
        if len(requests) != 1:
            raise ValueError(f"blip3o supports batch_size=1, got {len(requests)}")

        formatted = _format_prompt(requests[0].prompt, self._conv_templates)
        gen_kwargs = {"guidance_scale": self.guidance_scale, **self.gen_kwargs}
        out = self._pipe(formatted, **gen_kwargs)
        return [out.image]
