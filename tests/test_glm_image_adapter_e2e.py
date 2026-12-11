"""glm_image picks its image processor backend without transformers' deprecated use_fast parameter.

backend="pil" / "torchvision" replaces use_fast=False / True across supported transformers versions.
"""

from __future__ import annotations

from typing import Any

import pytest

from img_eval.models import glm_image


@pytest.mark.parametrize(
    ("kwargs", "backend"),
    [
        ({}, "pil"),
        ({"use_fast_processor": True}, "torchvision"),
        ({"pipeline_load_kwargs": {"use_fast": True}}, "torchvision"),
    ],
)
def test_processor_backend_replaces_use_fast(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any], backend: str
) -> None:
    processor_calls: list[dict[str, Any]] = []
    pipeline_calls: list[dict[str, Any]] = []

    class _Pipeline:
        def __call__(self, prompt: Any = None, height: int = 0, width: int = 0) -> None: ...

    def _processor(path: str, **load: Any) -> object:
        processor_calls.append(load)
        return object()

    def _pipeline(path: str, **load: Any) -> _Pipeline:
        pipeline_calls.append(load)
        return _Pipeline()

    monkeypatch.setattr(glm_image.GlmImageProcessor, "from_pretrained", _processor)
    monkeypatch.setattr(glm_image.GlmImagePipeline, "from_pretrained", _pipeline)
    monkeypatch.setattr(glm_image, "place_pipeline", lambda *args, **kw: None)

    glm_image.GlmImageModel(model_name="glm_image", model_path="zai-org/GLM-Image", device="cpu", **kwargs)

    assert processor_calls == [{"subfolder": "processor", "backend": backend}]
    assert "use_fast" not in pipeline_calls[0]
