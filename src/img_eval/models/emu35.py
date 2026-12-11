"""Emu3.5-Image (BAAI) — T2I via transformers 5 native Emu3 + injected Q/K norm + IBQ VQVAE."""

from __future__ import annotations

import importlib
import logging
import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model

logger = logging.getLogger(__name__)


# Parts of this module are adapted from two Apache-2.0 projects and changed for this adapter:
# - The prompt templates, the aspect-ratio table, _filter_logits and _Emu35ImageLogitsProcessor follow
#   configs/example_config_t2i.py and src/utils/logits_processor.py of https://github.com/baaivision/Emu3.5,
#   rewritten as one logits processor for a single image with "no_text" guidance.
#   Copyright 2025 BAAI. and/or its affiliates.
# - _forward in _patch_emu3_qk_norm is Emu3Attention.forward of transformers 5.19.0
#   (src/transformers/models/emu3/modeling_emu3.py in https://github.com/huggingface/transformers) with the query and
#   key normalization added. Copyright 2024 HuggingFace Inc. team. All rights reserved.
_T2I_TEMPLATE = (
    "<|extra_203|>You are a helpful assistant for t2i task. "
    "USER: {question} ASSISTANT: <|extra_100|>"
)
# Unconditional ("no_text") prompt used for classifier-free guidance, as in upstream configs/example_config_t2i.py.
_UNCONDITIONAL_PROMPT = "<|extra_203|>You are a helpful assistant. USER:  ASSISTANT: <|extra_100|>"

_ASPECT_RATIOS = {
    "4:3": (55, 73), "21:9": (41, 97), "16:9": (47, 85), "3:2": (52, 78),
    "1:1": (64, 64), "3:4": (73, 55), "9:16": (85, 47), "2:3": (78, 52),
    "default": (55, 73),
}

_BOI_ID = 151852
_EOI_ID = 151853
_IMG_ID = 151851
_EOL_ID = 151846
_VISUAL_OFFSET = 151854


def _filter_logits(scores: torch.Tensor, top_k: int, top_p: float, temperature: float) -> torch.Tensor:
    """Temperature, then top-k, then top-p (upstream `apply_differential_topk`)."""
    if temperature != 1.0:
        scores = scores / temperature
    if 0 < top_k < scores.size(-1):
        scores = scores.masked_fill(scores < torch.topk(scores, top_k)[0][..., -1, None], float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scores, descending=True)
        remove = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        scores = scores.masked_fill(remove.scatter(1, sorted_indices, remove), float("-inf"))
    return scores


def _force_token(scores: torch.Tensor, token_id: int) -> torch.Tensor:
    forced = torch.full_like(scores, float("-inf"))
    forced[:, token_id] = 0.0
    return forced


class _Emu35ImageLogitsProcessor:
    """Generate one Emu3.5 image using upstream's differential top-k sampling.

    Sample text first, then force the trained size header and image token. Emit rows with EOL markers and apply
    classifier-free guidance against a cached ``no_text`` branch on visual tokens.
    """

    def __init__(
        self,
        model: Any,
        unconditional_ids: torch.Tensor,
        header_ids: list[int],
        height: int,
        width: int,
        guidance_scale: float,
        image_sampling: tuple[int, float, float],
        text_sampling: tuple[int, float, float],
    ) -> None:
        self.model = model
        self.header_ids = list(header_ids)
        self.height, self.width = int(height), int(width)
        self.guidance_scale = float(guidance_scale)
        self.image_sampling = image_sampling
        self.text_sampling = text_sampling
        self._unc_ids = unconditional_ids
        self._unc_cache: Any = None
        self._boi_pos: int | None = None
        self._img_pos: int | None = None

    def _unconditional_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        self._unc_ids = torch.cat([self._unc_ids, input_ids[:, -1:].to(self._unc_ids.device)], dim=1)
        step_ids = self._unc_ids if self._unc_cache is None else self._unc_ids[:, -1:]
        out = self.model(step_ids, past_key_values=self._unc_cache, use_cache=True)
        self._unc_cache = out.past_key_values
        return out.logits[:, -1]

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        length = input_ids.shape[1]
        if self._boi_pos is None and int(input_ids[0, -1]) == _BOI_ID:
            self._boi_pos = length - 1
        if self._boi_pos is None:
            text_scores = scores.clone()
            text_scores[:, _VISUAL_OFFSET:] = float("-inf")
            return _filter_logits(text_scores, *self.text_sampling)

        # Every image-phase token goes through the unconditional branch so its KV cache stays aligned.
        unconditional = self._unconditional_logits(input_ids) if self.guidance_scale != 1.0 else None
        if self._img_pos is None:
            if int(input_ids[0, -1]) != _IMG_ID:
                header_idx = length - self._boi_pos - 1
                forced = self.header_ids[header_idx] if header_idx < len(self.header_ids) else _IMG_ID
                return _force_token(scores, forced)
            self._img_pos = length - 1

        position = length - self._img_pos
        if position == self.height * (self.width + 1):
            return _force_token(scores, _EOI_ID)
        if position % (self.width + 1) == 0:
            return _force_token(scores, _EOL_ID)
        guided = torch.log_softmax(scores.float(), dim=-1)
        if unconditional is not None:
            uncond = torch.log_softmax(unconditional.float().to(guided.device), dim=-1)
            guided = self.guidance_scale * (guided - uncond) + uncond
        guided[:, :_VISUAL_OFFSET] = float("-inf")
        return _filter_logits(guided, *self.image_sampling)


def _patch_emu3_qk_norm() -> None:
    from transformers.models.emu3.modeling_emu3 import Emu3Attention
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    if getattr(Emu3Attention, "_img_eval_qk_norm", False):
        return

    _orig_init = Emu3Attention.__init__

    def _init(self, config, layer_idx=None, *args, **kwargs):
        _orig_init(self, config, layer_idx=layer_idx, *args, **kwargs)
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        eps = getattr(config, "rms_norm_eps", 1e-6)
        self.q_norm = LlamaRMSNorm(head_dim, eps=eps)
        self.k_norm = LlamaRMSNorm(head_dim, eps=eps)

    def _forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                 past_key_values=None, cache=None, **kwargs):
        from transformers.models.emu3.modeling_emu3 import (
            ALL_ATTENTION_FUNCTIONS,
            apply_rotary_pos_emb,
            eager_attention_forward,
        )
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # The decoder layer passes the KV cache as `cache` from transformers 5.24, as `past_key_values` before.
        cache = past_key_values if cache is None else cache
        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx)

        attn_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attn_interface(
            self, query_states, key_states, value_states, attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling, **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    Emu3Attention.__init__ = _init
    Emu3Attention.forward = _forward
    Emu3Attention._img_eval_qk_norm = True


def _load_qk_norm_weights(model, model_path: str) -> int:
    from huggingface_hub import snapshot_download
    from safetensors.torch import safe_open

    local_dir = model_path if os.path.isdir(model_path) else snapshot_download(repo_id=model_path)
    shards = sorted(Path(local_dir).glob("model*.safetensors")) or sorted(Path(local_dir).glob("*.safetensors"))
    loaded = 0
    for shard in shards:
        with safe_open(str(shard), framework="pt") as f:
            for key in f.keys():
                if "self_attn.q_norm.weight" not in key and "self_attn.k_norm.weight" not in key:
                    continue
                tensor = f.get_tensor(key)
                obj = model
                attrs = key.split(".")
                for a in attrs[:-1]:
                    obj = getattr(obj, a) if not a.isdigit() else obj[int(a)]
                target = getattr(obj, attrs[-1])
                with torch.no_grad():
                    target.data = tensor.to(device=target.device, dtype=target.dtype)
                loaded += 1
    return loaded


def _seed_repo_src(repo_dir: Path) -> None:
    sys.modules.pop("src", None)
    fake = types.ModuleType("src")
    fake.__path__ = [str(repo_dir / "src")]
    sys.modules["src"] = fake
    importlib.import_module("src.vision_tokenizer")
    importlib.import_module("src.utils")


def _local_vq_dir(vq_path: str) -> str:
    """Resolve an IBQ tokenizer directory without importing a Hub repo's custom code.

    For Hub IDs, download only ``config.yaml`` and ``model.ckpt``.
    """
    local = os.path.expanduser(vq_path)
    if os.path.isdir(local):
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=vq_path, allow_patterns=["config.yaml", "model.ckpt"])


def _decode_image(token_ids: torch.Tensor, vq_model, vq_device, boi_id, eoi_id,
                  visual_offset, target_hw) -> Image.Image:
    ids = token_ids.tolist()
    start = ids.index(boi_id) + 1
    end = ids.index(eoi_id, start) if eoi_id in ids[start:] else len(ids)
    block = ids[start:end]

    target_h, target_w = target_hw
    flat = [t - visual_offset for t in block if t >= visual_offset][:target_h * target_w]
    if len(flat) < target_h * target_w:
        raise RuntimeError(f"emu35: only {len(flat)} visual tokens; need {target_h * target_w}")
    grid_rows = [flat[i * target_w:(i + 1) * target_w] for i in range(target_h)]

    grid = torch.tensor(grid_rows, dtype=torch.long, device=vq_device)
    h, w = grid.shape
    decoded = vq_model.decode_code(grid[None], shape=(1, h, w, 256)).float()
    decoded = decoded[0].permute(1, 2, 0)
    arr = ((decoded + 1.0) * 127.5).clamp(0, 255).detach().cpu().numpy().astype(np.uint8)
    return Image.fromarray(arr)


@register_image_model("emu35")
class Emu35Model(BaseImageModel):
    """BAAI Emu3.5-Image adapter on transformers 5 native Emu3 (T2I only)."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        repo_path: str,
        vq_path: str = "BAAI/Emu3.5-VisionTokenizer",
        device: str = "auto",
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        aspect_ratio: str = "default",
        max_new_tokens: int = 5120,
        guidance_scale: float = 5.0,
        image_top_k: int = 5120,
        image_top_p: float = 1.0,
        image_temperature: float = 1.0,
        text_top_k: int = 1024,
        text_top_p: float = 0.9,
        text_temperature: float = 1.0,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        accelerator = self._setup_distributed(device)
        if accelerator.num_processes > 1:
            raise NotImplementedError("emu35 single-GPU only; multi-GPU sharding is not implemented")
        device_token = str(device).strip().lower()

        repo_dir = Path(repo_path).expanduser().resolve()
        if not repo_dir.is_dir():
            raise ValueError(
                f"emu35.repo_path must be an existing directory: {repo_dir}. "
                "Setup: git clone https://github.com/baaivision/Emu3.5 to this path."
            )

        _seed_repo_src(repo_dir)
        _patch_emu3_qk_norm()

        from transformers import Emu3ForCausalLM

        torch_dtype = self._DTYPE_MAP.get(dtype, torch.bfloat16)
        load_kwargs = {
            "dtype": torch_dtype,
            "attn_implementation": attn_implementation,
            "device_map": "auto" if device_token in {"", "auto"} else {"": self.device},
        }
        self._model = Emu3ForCausalLM.from_pretrained(model_path, **load_kwargs)
        self._model.eval()

        n_loaded = _load_qk_norm_weights(self._model, model_path)
        logger.info("emu35: loaded %d q_norm/k_norm tensors", n_loaded)

        tokenizer_dir = repo_dir / "src" / "tokenizer_emu3_ibq"
        from img_eval.models._repo_path import inject_repo_path
        inject_repo_path("emu35", repo_dir)
        inject_repo_path("emu35", tokenizer_dir)
        from tokenization_emu3 import Emu3Tokenizer  # type: ignore
        self._tokenizer = Emu3Tokenizer(
            vocab_file=str(tokenizer_dir / "emu3.tiktoken"),
            special_tokens_file=str(tokenizer_dir / "emu3_vision_tokens.txt"),
        )

        from src.vision_tokenizer import build_vision_tokenizer  # type: ignore
        # With 2+ GPUs the tokenizer goes on the last one, away from the bulk of the device_map="auto" LM shards.
        vq_device = (
            f"cuda:{torch.cuda.device_count() - 1}"
            if torch.cuda.is_available() and torch.cuda.device_count() >= 2
            else self.device
        )
        self._vq_model = build_vision_tokenizer("ibq", _local_vq_dir(vq_path), device=vq_device).eval()
        self._vq_device = vq_device

        st = self._tokenizer.special_tokens
        self._bos_id = st.get("<|extra_203|>")
        self._pad_id = st.get("<|endoftext|>")
        self._boi_id = st.get("<|image start|>", _BOI_ID)
        self._eoi_id = st.get("<|image end|>", _EOI_ID)
        self._visual_offset = st.get("<|visual token 000000|>", _VISUAL_OFFSET)

        self._target_hw = _ASPECT_RATIOS.get(aspect_ratio, _ASPECT_RATIOS["default"])
        self.max_new_tokens = int(max_new_tokens)
        self.guidance_scale = float(guidance_scale)
        self.image_sampling = (int(image_top_k), float(image_top_p), float(image_temperature))
        self.text_sampling = (int(text_top_k), float(text_top_p), float(text_temperature))
        self.gen_kwargs = dict(diffusers_kwargs or {})

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if any(r.conditioning_images for r in requests):
            raise ValueError("emu35 does not support image editing")
        if len(requests) != 1:
            raise ValueError(f"emu35 supports batch_size=1, got {len(requests)} requests")

        text = _T2I_TEMPLATE.format(question=requests[0].prompt)
        ids = self._tokenizer.encode(text, return_tensors="pt", add_special_tokens=False)
        if self._bos_id is not None and ids[0, 0].item() != self._bos_id:
            ids = torch.cat([torch.tensor([[self._bos_id]], dtype=ids.dtype), ids], dim=1)
        input_device = next(self._model.parameters()).device
        ids = ids.to(input_device)
        unconditional_ids = self._tokenizer.encode(
            _UNCONDITIONAL_PROMPT, return_tensors="pt", add_special_tokens=False
        ).to(input_device)

        from transformers.generation.logits_process import LogitsProcessorList
        target_h, target_w = self._target_hw
        lp = LogitsProcessorList([
            _Emu35ImageLogitsProcessor(
                model=self._model,
                unconditional_ids=unconditional_ids,
                header_ids=self._tokenizer.encode(f"{target_h}*{target_w}", add_special_tokens=False),
                height=target_h,
                width=target_w,
                guidance_scale=self.guidance_scale,
                image_sampling=self.image_sampling,
                text_sampling=self.text_sampling,
            )
        ])

        # All sampling filters live in the processor; top_k=0 / top_p=1 / temperature=1 keep HF's warpers out.
        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            top_k=0,
            top_p=1.0,
            temperature=1.0,
            pad_token_id=self._pad_id if self._pad_id is not None else 0,
            eos_token_id=self._eoi_id,
            **self.gen_kwargs,
        )

        with torch.no_grad():
            out = self._model.generate(ids, logits_processor=lp, **gen_kwargs)

            new_ids = out[0, ids.shape[1]:]
            img = _decode_image(
                new_ids, self._vq_model, self._vq_device,
                self._boi_id, self._eoi_id, self._visual_offset,
                self._target_hw,
            )
        return [img]
