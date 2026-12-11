"""LLaDA-Uni / LLaDA-o diffusion language model T2I (Ant Group / inclusionAI)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model

logger = logging.getLogger(__name__)


@register_image_model("llada")
class LLaDAModel(BaseImageModel):
    """inclusionAI LLaDA2.0-Uni / LLaDA-o adapter — diffusion LM emits VQ tokens decoded via repo's decoder."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        repo_path: str,
        device: str = "auto",
        dtype: str = "bfloat16",
        device_map: Any | None = "cuda",
        trust_remote_code: bool = False,
        steps: int = 8,
        cfg_scale: float = 2.0,
        decode_steps: int = 8,
        decode_mode: str = "decoder-turbo",
        mode: str | None = None,  # "thinking" enables CoT before generation
        thinking_steps: int | None = None,
        thinking_gen_length: int | None = None,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        self._setup_distributed(device)

        repo_dir = Path(repo_path).expanduser().resolve()
        if not repo_dir.is_dir():
            raise ValueError(
                f"llada.repo_path must be an existing directory: {repo_dir}. "
                "Setup: git clone https://github.com/inclusionAI/LLaDA2.0-Uni to this path "
                "(must contain the decoder/ package); model_path is a separate local snapshot of the HF weights repo."
            )
        from img_eval.models._repo_path import inject_repo_path
        inject_repo_path("llada", repo_dir)
        if not Path(model_path).is_dir():
            # The repo's VQ decoder reads its weights from this directory, so a Hub id does not work here.
            raise ValueError(
                f"llada.model_path must be a local directory: {model_path}. "
                "Setup: git clone https://huggingface.co/inclusionAI/LLaDA2.0-Uni to this path."
            )

        from decoder import decode_vq_tokens  # type: ignore

        self._decode_vq_tokens = decode_vq_tokens
        torch_dtype = self._DTYPE_MAP.get(dtype, torch.bfloat16)
        if trust_remote_code:
            logger.warning("trust_remote_code=True for llada (model_path=%s)", model_path)
        self._tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=device_map,
            dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        ).eval()
        self._model.tokenizer = self._tokenizer

        self.steps = int(steps)
        self.cfg_scale = float(cfg_scale)
        self.decode_steps = int(decode_steps)
        self.decode_mode = str(decode_mode)
        self.mode = mode
        self.thinking_steps = thinking_steps
        self.thinking_gen_length = thinking_gen_length
        self.gen_kwargs = dict(diffusers_kwargs or {})

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if any(r.conditioning_images for r in requests):
            raise ValueError("llada does not support image editing (conditioning_images)")
        if len(requests) != 1:
            raise ValueError(f"llada supports batch_size=1, got {len(requests)} requests")

        request = requests[0]
        kwargs: dict[str, Any] = {
            "image_h": 1024,
            "image_w": 1024,
            "steps": self.steps,
            "cfg_scale": self.cfg_scale,
        }
        if self.mode is not None:
            kwargs["mode"] = self.mode
            if self.thinking_steps is not None:
                kwargs["thinking_steps"] = int(self.thinking_steps)
            if self.thinking_gen_length is not None:
                kwargs["thinking_gen_length"] = int(self.thinking_gen_length)
        kwargs.update(self.gen_kwargs)

        result = self._model.generate_image(request.prompt, **kwargs)
        image = self._decode_vq_tokens(
            result["token_ids"], result["h"], result["w"], self.model_path, self.device,
            num_steps=self.decode_steps, decode_mode=self.decode_mode,
        )
        return [image]
