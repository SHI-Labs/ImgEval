"""step1x_edit tokenizes text-only processor calls with the tokenizer.

The Step1X-Edit repository tokenizes pieces of a templated prompt, image placeholders included, with ``images=None``.
transformers 5.23+ processors raise on placeholders without images; before, they tokenized the text as it is.
"""

from __future__ import annotations

from typing import Any

from img_eval.models.step1x_edit import _tokenize_text_only_calls


class _Processor:
    """A processor that, like transformers 5.23+, rejects image placeholders when no image is passed."""

    def __init__(self) -> None:
        self.tokenizer = lambda text, **kwargs: ("tokenizer", text, kwargs)

    def __call__(self, images: Any = None, text: Any = None, videos: Any = None, **kwargs: Any) -> Any:
        if images is None and videos is None:
            raise ValueError("Found 1 <|image_pad|> tokens in the text but no images were passed.")
        return ("processor", text, images, kwargs)


def test_text_only_processor_calls_go_to_the_tokenizer() -> None:
    processor = _Processor()
    _tokenize_text_only_calls(processor)

    assert isinstance(processor, _Processor)
    text = "<|vision_start|><|image_pad|><|vision_end|>make the car blue"
    assert processor(text=text, images=None, videos=None, padding=True, return_tensors="pt") == (
        "tokenizer", text, {"padding": True, "return_tensors": "pt"},
    )
    # Calls with an image still go through the processor.
    assert processor(text=[text], images=["image"], padding=True) == ("processor", [text], ["image"], {"padding": True})
