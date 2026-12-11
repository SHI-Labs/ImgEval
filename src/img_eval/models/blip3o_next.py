"""BLIP3o-NEXT (Salesforce) — AR (Qwen3) + diffusion decoder; T2I only.

Targets ``BLIP3o/BLIP3o-NEXT-{Pretrain,SFT,GRPO-Geneval,GRPO-TexT}-3B``.
Requires the ``BLIP3o-NEXT`` branch of ``JiuhaiChen/BLIP3o`` cloned to ``repo_path``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model


def _resolve_model_path(model_path: str) -> str:
    if os.path.isdir(model_path):
        return model_path
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=model_path)


def _patch_ta_tok_from_checkpoint() -> None:
    """Reimplement TextAlignedTokenizer.from_checkpoint to fit transformers 5 + meta-init."""
    from tok.ta_tok import TextAlignedTokenizer  # type: ignore

    if getattr(TextAlignedTokenizer, "_img_eval_from_checkpoint_patched", False):
        return

    @classmethod
    def _from_checkpoint(cls, ckpt_arg, load_teacher=True, **kwargs):
        import tok.ta_tok as _tt
        # The vendored teacher checkpoint uses pickle; scope weights_only=False to this load.
        raw = torch.load(_tt.ckpt_path, map_location="cpu", weights_only=False)
        ckpt_kwargs = raw["model"]["args"]
        sd = raw["model"]["sd"]
        if not load_teacher:
            sd = {k: v for k, v in sd.items() if not k.startswith("teacher")}
        # Transformers 5's Siglip2VisionModel has no `.vision_model` wrapper.
        sd = {k.replace("decoder.vision_model.", "decoder."): v for k, v in sd.items()}
        model = cls(**kwargs, **ckpt_kwargs)
        # assign=True materializes parameters created by the enclosing meta-init loader.
        model.load_state_dict(sd, strict=True, assign=True)
        return model

    TextAlignedTokenizer.from_checkpoint = _from_checkpoint
    TextAlignedTokenizer._img_eval_from_checkpoint_patched = True


def _build_prompt(tokenizer: Any, prompt: str, scale: int) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": f"Please generate image based on the following caption: {prompt}"},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text + f"<im_start><S{scale}>"


@register_image_model("blip3o_next")
class BLIP3oNextModel(BaseImageModel):
    """BLIP3o-NEXT-3B adapter (T2I only; AR Qwen3 backbone + SANA-VAE diffusion decoder)."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        repo_path: str,
        device: str = "auto",
        dtype: str = "bfloat16",
        scale: int = 0,
        seq_len: int = 729,
        top_p: float = 0.95,
        top_k: int = 1200,
        temperature: float = 1.0,
        guidance_scale: float = 2.0,
        num_inference_steps: int = 30,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        self._setup_distributed(device)

        from img_eval.models._transformers5_compat import install_all
        install_all()

        repo_dir = Path(repo_path).expanduser().resolve()
        if not repo_dir.is_dir():
            raise ValueError(
                f"blip3o_next.repo_path must be an existing directory: {repo_dir}. "
                "Setup: git clone -b BLIP3o-NEXT https://github.com/JiuhaiChen/BLIP3o to this path."
            )
        from img_eval.models._repo_path import inject_repo_path
        inject_repo_path("blip3o_next", repo_dir)

        from blip3o.model import blip3oQwenForInferenceLM  # type: ignore
        from transformers import AutoTokenizer

        _patch_ta_tok_from_checkpoint()

        torch_dtype = self._DTYPE_MAP.get(dtype, torch.bfloat16)
        local_path = _resolve_model_path(model_path)

        self._tokenizer = AutoTokenizer.from_pretrained(local_path)
        self._model = blip3oQwenForInferenceLM.from_pretrained(
            local_path, dtype=torch_dtype,
        ).to(self.device).eval()

        self.scale = int(scale)
        self.seq_len = int(seq_len)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.guidance_scale = float(guidance_scale)
        self.num_inference_steps = int(num_inference_steps)
        self.gen_kwargs = dict(diffusers_kwargs or {})

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if any(r.conditioning_images for r in requests):
            raise ValueError("blip3o_next does not support image editing")
        if len(requests) != 1:
            raise ValueError(f"blip3o_next supports batch_size=1, got {len(requests)}")

        text = _build_prompt(self._tokenizer, requests[0].prompt, self.scale)
        inputs = self._tokenizer(
            [text], return_tensors="pt", padding=True, truncation=True, padding_side="left",
        )
        _, output_images = self._model.generate_images(
            inputs.input_ids.to(self.device),
            inputs.attention_mask.to(self.device),
            max_new_tokens=self.seq_len,
            do_sample=True,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            guidance_scale=self.guidance_scale,
            num_inference_steps=self.num_inference_steps,
            **self.gen_kwargs,
        )
        return [output_images[0]]
