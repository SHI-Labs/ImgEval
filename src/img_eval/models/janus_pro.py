"""Janus-Pro autoregressive T2I model (DeepSeek)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model

logger = logging.getLogger(__name__)


def _patch_janus_pretrained_configs(janus_models_module: Any) -> None:
    """Reset Janus's `params = {}` mutable defaults and backfill `all_tied_weights_keys`."""
    if getattr(janus_models_module, "_img_eval_patched", False):
        return

    from attrdict import AttrDict
    from janus.models.modeling_vlm import (  # type: ignore
        AlignerConfig,
        GenAlignerConfig,
        GenHeadConfig,
        GenVisionConfig,
        MultiModalityCausalLM,
        VisionConfig,
    )

    def _make_params_wrapper(orig_init):
        def _wrapped_init(self, _orig=orig_init, _AD=AttrDict, **kwargs):
            _orig(self, **kwargs)
            if not isinstance(getattr(self, "params", None), _AD):
                self.params = _AD()

        return _wrapped_init

    for cfg_cls in (VisionConfig, AlignerConfig, GenVisionConfig, GenAlignerConfig, GenHeadConfig):
        if getattr(cfg_cls, "_img_eval_params_patched", False):
            continue
        cfg_cls.__init__ = _make_params_wrapper(cfg_cls.__init__)
        cfg_cls._img_eval_params_patched = True

    if not hasattr(MultiModalityCausalLM, "all_tied_weights_keys"):
        MultiModalityCausalLM.all_tied_weights_keys = {}

    janus_models_module._img_eval_patched = True


# _generate_one is adapted from generation_inference.py of deepseek-ai/Janus (the prompt formatting and `generate`),
# https://github.com/deepseek-ai/Janus/blob/1daa72fa409002d40931bd7b36a9280362469ead/generation_inference.py,
# changed to take one prompt and a device and to return a PIL image. That file is under the MIT License:
#
# Copyright (c) 2023-2024 DeepSeek.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
@torch.inference_mode()
def _generate_one(
    vl_gpt: Any,
    vl_chat_processor: Any,
    prompt: str,
    device: str,
    temperature: float,
    cfg_weight: float,
    image_token_num_per_image: int,
    img_size: int,
    patch_size: int,
) -> Image.Image:
    conversation = [
        {"role": "<|User|>", "content": prompt},
        {"role": "<|Assistant|>", "content": ""},
    ]
    sft_format = vl_chat_processor.apply_sft_template_for_multi_turn_prompts(
        conversations=conversation,
        sft_format=vl_chat_processor.sft_format,
        system_prompt="",
    )
    full_prompt = sft_format + vl_chat_processor.image_start_tag

    input_ids = torch.LongTensor(vl_chat_processor.tokenizer.encode(full_prompt))

    parallel_size = 1
    tokens = torch.zeros((parallel_size * 2, len(input_ids)), dtype=torch.int).to(device)
    for i in range(parallel_size * 2):
        tokens[i, :] = input_ids
        if i % 2 != 0:
            tokens[i, 1:-1] = vl_chat_processor.pad_id
    inputs_embeds = vl_gpt.language_model.get_input_embeddings()(tokens)

    generated_tokens = torch.zeros(
        (parallel_size, image_token_num_per_image), dtype=torch.int,
    ).to(device)

    past_key_values = None
    for i in range(image_token_num_per_image):
        outputs = vl_gpt.language_model.model(
            inputs_embeds=inputs_embeds,
            use_cache=True,
            past_key_values=past_key_values,
        )
        past_key_values = outputs.past_key_values
        logits = vl_gpt.gen_head(outputs.last_hidden_state[:, -1, :])
        logit_cond = logits[0::2, :]
        logit_uncond = logits[1::2, :]
        logits = logit_uncond + cfg_weight * (logit_cond - logit_uncond)
        probs = torch.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        generated_tokens[:, i] = next_token.squeeze(dim=-1)
        next_token = torch.cat([next_token.unsqueeze(dim=1), next_token.unsqueeze(dim=1)], dim=1).view(-1)
        inputs_embeds = vl_gpt.prepare_gen_img_embeds(next_token).unsqueeze(dim=1)

    decoded = vl_gpt.gen_vision_model.decode_code(
        generated_tokens.to(dtype=torch.int),
        shape=[parallel_size, 8, img_size // patch_size, img_size // patch_size],
    )
    decoded = decoded.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
    decoded = np.clip((decoded + 1) / 2 * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(decoded[0])


@register_image_model("janus_pro")
class JanusProModel(BaseImageModel):
    """DeepSeek Janus-Pro T2I adapter (manual AR loop with CFG, fixed 384x384)."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        repo_path: str,
        device: str = "auto",
        dtype: str = "bfloat16",
        temperature: float = 1.0,
        cfg_weight: float = 5.0,
        image_token_num_per_image: int = 576,
        img_size: int = 384,
        patch_size: int = 16,
        trust_remote_code: bool = False,
    ) -> None:
        super().__init__(model_name, model_path)

        self._setup_distributed(device)

        repo_dir = Path(repo_path).expanduser().resolve()
        if not repo_dir.is_dir():
            raise ValueError(
                f"janus_pro.repo_path must be an existing directory: {repo_dir}. "
                "Setup: git clone https://github.com/deepseek-ai/Janus to this path."
            )
        from img_eval.models._repo_path import inject_repo_path
        inject_repo_path("janus_pro", repo_dir)

        from img_eval.models._transformers5_compat import install_all as _install_compat
        _install_compat()

        import janus.models as _janus_models  # type: ignore
        from janus.models import VLChatProcessor  # type: ignore

        _patch_janus_pretrained_configs(_janus_models)

        self._vl_chat_processor = VLChatProcessor.from_pretrained(model_path)
        torch_dtype = self._DTYPE_MAP.get(dtype, torch.bfloat16)
        if trust_remote_code:
            logger.warning("trust_remote_code=True for janus_pro (model_path=%s)", model_path)
        self._vl_gpt = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        # Janus AR loop assumes eager attention; sdpa accumulates numerical drift over
        # 576 AR steps and corrupts the generated image.
        self._vl_gpt.language_model.config._attn_implementation = "eager"
        self._vl_gpt = self._vl_gpt.to(torch_dtype).to(self.device).eval()

        self.temperature = float(temperature)
        self.cfg_weight = float(cfg_weight)
        self.image_token_num_per_image = int(image_token_num_per_image)
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if any(r.conditioning_images for r in requests):
            raise ValueError("janus_pro does not support image editing (conditioning_images)")

        return [
            _generate_one(
                self._vl_gpt,
                self._vl_chat_processor,
                r.prompt,
                self.device,
                self.temperature,
                self.cfg_weight,
                self.image_token_num_per_image,
                self.img_size,
                self.patch_size,
            )
            for r in requests
        ]
