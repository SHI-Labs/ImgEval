"""emu3 passes `diffusers_kwargs` to the model's `generate()`."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from PIL import Image

from img_eval.inference.base import Instance
from img_eval.models.emu3 import Emu3Model


class _Inputs(dict):
    """What the Emu3 processor returns: a mapping of tensors that also reads as attributes."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def to(self, device: object) -> _Inputs:
        return self


class _Processor:
    tokenizer = SimpleNamespace(
        image_wrapper_token_id=1, eoi_token_id=2, eos_token_id=3, pad_token_id=0, eof_token_id=4,
        encode=lambda text, return_tensors: torch.tensor([[5]]),
    )

    def __call__(self, text: list[str], **kwargs: Any) -> _Inputs:
        rows = len(text)
        return _Inputs(
            input_ids=torch.ones(rows, 4, dtype=torch.long),
            attention_mask=torch.ones(rows, 4, dtype=torch.long),
            image_sizes=torch.tensor([[2, 2]] * rows),
        )

    def postprocess(self, images: list[torch.Tensor], return_tensors: str) -> dict[str, list[Image.Image]]:
        return {"pixel_values": [Image.new("RGB", (8, 8)) for _ in images]}


class _Model:
    """Like `Emu3ForConditionalGeneration.generate`: a few named parameters, the sampling options in `**kwargs`."""

    device = torch.device("cpu")
    vocabulary_mapping = SimpleNamespace(image_tokens=(7, 8))

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate(self, inputs: Any = None, generation_config: Any = None, prefix_allowed_tokens_fn: Any = None,
                 negative_prompt_ids: Any = None, negative_prompt_attention_mask: Any = None, **kwargs: Any) -> Any:
        self.calls.append({
            "prefix_allowed_tokens_fn": prefix_allowed_tokens_fn,
            "negative_prompt_ids": negative_prompt_ids,
            "negative_prompt_attention_mask": negative_prompt_attention_mask,
            **kwargs,
        })
        rows = kwargs["input_ids"].shape[0]
        return SimpleNamespace(sequences=torch.ones(rows, 4 + 6, dtype=torch.long))

    def decode_image_tokens(self, image_tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        return torch.zeros(image_tokens.shape[0], 3, 8, 8)


def _emu3(gen_kwargs: dict[str, Any]) -> Emu3Model:
    model = Emu3Model.__new__(Emu3Model)  # nothing is loaded
    model.model, model.processor = _Model(), _Processor()
    model.max_new_tokens, model.do_sample = 9000, True
    model.temperature, model.top_k, model.top_p = None, 2048, None
    model.guidance_scale, model.positive_suffix, model.negative_prompt = 3.0, " suffix", "negative"
    model.gen_kwargs = gen_kwargs
    return model


def _requests(count: int) -> list[Instance]:
    return [Instance(arguments=(f"p{i}", f"/tmp/{i}.png", f"id-{i}", i, "default")) for i in range(count)]


def test_diffusers_kwargs_reach_generate() -> None:
    """`generate()` takes most sampling options (`repetition_penalty`, `num_beams`, ...) through `**kwargs`, not as
    named parameters: every key of `diffusers_kwargs` is passed on, whether `generate()` names it or not, and
    overrides the adapter's own setting."""
    model = _emu3({"repetition_penalty": 1.1, "max_new_tokens": 100})

    assert len(model.generate(_requests(2))) == 2

    (call,) = model.model.calls
    assert call["repetition_penalty"] == 1.1
    assert call["max_new_tokens"] == 100
    assert (call["top_k"], call["guidance_scale"], call["do_sample"]) == (2048, 3.0, True)


def test_without_diffusers_kwargs_generate_gets_the_adapter_s_settings_only() -> None:
    model = _emu3({})

    model.generate(_requests(1))

    (call,) = model.model.calls
    assert sorted(call) == [
        "attention_mask", "do_sample", "guidance_scale", "input_ids", "max_new_tokens",
        "negative_prompt_attention_mask", "negative_prompt_ids", "prefix_allowed_tokens_fn",
        "return_dict_in_generate", "top_k",
    ]
    assert (call["max_new_tokens"], call["top_k"], call["guidance_scale"]) == (9000, 2048, 3.0)
