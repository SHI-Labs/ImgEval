"""Emu3-Gen image generation model (BAAI, autoregressive)."""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, Emu3ForConditionalGeneration

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model

# Emu3Model.generate, the prompt suffix and the negative prompt follow the "Image generation inference" example of the
# transformers Emu3 documentation (docs/source/en/model_doc/emu3.md in https://github.com/huggingface/transformers,
# 5.19.0; Apache-2.0), including its prefix_allowed_tokens_fn, changed to run this adapter's requests and settings.
# Copyright 2024 The HuggingFace Team. All rights reserved.
_DEFAULT_POSITIVE_SUFFIX = " masterpiece, film grained, best quality."

_DEFAULT_NEGATIVE_PROMPT = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, "
    "extra digit, fewer digits, cropped, worst quality, low quality, "
    "normal quality, jpeg artifacts, signature, watermark, username, blurry."
)


@register_image_model("emu3")
class Emu3Model(BaseImageModel):
    """BAAI Emu3-Gen-hf adapter (native transformers AR image generation)."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        device: str = "auto",
        dtype: str = "auto",
        device_map: Any | None = None,
        attn_implementation: str | None = None,
        max_new_tokens: int = 9000,
        do_sample: bool = True,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        guidance_scale: float = 3.0,
        positive_suffix: str | None = _DEFAULT_POSITIVE_SUFFIX,
        negative_prompt: str | None = _DEFAULT_NEGATIVE_PROMPT,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        accelerator = self._setup_distributed(device)
        if accelerator.num_processes > 1:
            device_map = "cuda"

        torch_dtype = self._DTYPE_MAP.get(dtype, torch.float16)
        load_kwargs: dict[str, Any] = {"dtype": torch_dtype, "low_cpu_mem_usage": True}
        if device_map is not None:
            load_kwargs["device_map"] = device_map
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation

        self.model = Emu3ForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
        if device_map is None:
            self.model = self.model.to(self.device)
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(model_path)

        self.max_new_tokens = int(max_new_tokens)
        self.do_sample = bool(do_sample)
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.guidance_scale = float(guidance_scale) if guidance_scale is not None else 1.0
        self.positive_suffix = positive_suffix or ""
        self.negative_prompt = negative_prompt or ""
        self.gen_kwargs = dict(diffusers_kwargs or {})

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if any(r.conditioning_images for r in requests):
            raise ValueError("emu3 does not support image editing (conditioning_images)")

        prompts = [f"{r.prompt}{self.positive_suffix}" for r in requests]
        inputs = self.processor(
            text=prompts, padding=True, return_tensors="pt", return_for_image_generation=True,
        ).to(self.model.device)
        image_sizes = inputs.pop("image_sizes")
        height = int(image_sizes[0][0])
        width = int(image_sizes[0][1])

        neg_inputs = None
        if self.guidance_scale > 1.0 and self.negative_prompt:
            neg_texts = [self.negative_prompt] * len(requests)
            neg_inputs = self.processor(
                text=neg_texts, padding=True, return_tensors="pt", return_for_image_generation=True,
            ).to(self.model.device)
            neg_inputs.pop("image_sizes", None)

        _holder = self.model
        while not hasattr(_holder, "vocabulary_mapping") and hasattr(_holder, "model"):
            _holder = _holder.model
        visual_tokens = _holder.vocabulary_mapping.image_tokens
        tok = self.processor.tokenizer
        device = self.model.device
        image_wrapper_token_id = torch.tensor([tok.image_wrapper_token_id], device=device)
        eoi_token_id = torch.tensor([tok.eoi_token_id], device=device)
        eos_token_id = torch.tensor([tok.eos_token_id], device=device)
        pad_token_id = torch.tensor([tok.pad_token_id], device=device)
        eof_token_id = torch.tensor([tok.eof_token_id], device=device)
        eol_token_id = tok.encode("<|extra_200|>", return_tensors="pt")[0]

        def prefix_allowed_tokens_fn(batch_id: int, input_ids: torch.Tensor) -> tuple:
            position = torch.nonzero(input_ids == image_wrapper_token_id, as_tuple=True)[0][0]
            offset = input_ids.shape[0] - position
            if offset % (width + 1) == 0:
                return (eol_token_id,)
            if offset == (width + 1) * height + 1:
                return (eof_token_id,)
            if offset == (width + 1) * height + 2:
                return (eoi_token_id,)
            if offset == (width + 1) * height + 3:
                return (eos_token_id,)
            if offset > (width + 1) * height + 3:
                return (pad_token_id,)
            return visual_tokens

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "prefix_allowed_tokens_fn": prefix_allowed_tokens_fn,
            "return_dict_in_generate": True,
        }
        if self.temperature is not None:
            gen_kwargs["temperature"] = float(self.temperature)
        if self.top_k is not None:
            gen_kwargs["top_k"] = int(self.top_k)
        if self.top_p is not None:
            gen_kwargs["top_p"] = float(self.top_p)
        if neg_inputs is not None:
            gen_kwargs["guidance_scale"] = self.guidance_scale
            gen_kwargs["negative_prompt_ids"] = neg_inputs.input_ids
            if "attention_mask" in neg_inputs:
                gen_kwargs["negative_prompt_attention_mask"] = neg_inputs.attention_mask
        gen_kwargs.update(self.gen_kwargs)

        out = self.model.generate(**inputs, **gen_kwargs)
        image_tokens = out.sequences[:, inputs.input_ids.shape[1]:]
        decoded = self.model.decode_image_tokens(image_tokens=image_tokens, height=height, width=width)
        post = self.processor.postprocess(list(decoded.float()), return_tensors="PIL.Image.Image")
        images = list(post["pixel_values"])
        if len(images) != len(requests):
            raise RuntimeError(f"Pipeline returned {len(images)} images for {len(requests)} requests")
        return images
