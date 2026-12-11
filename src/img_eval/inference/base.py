"""Minimal model-side abstractions for image generation."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from PIL import Image, ImageOps

from img_eval.runtime_types import ConditioningImage, GenerationRequestType


def load_rgb_image(payload: str | Image.Image) -> Image.Image:
    """Load and normalize an image to RGB, handling EXIF rotation."""
    if isinstance(payload, Image.Image):
        return ImageOps.exif_transpose(payload).convert("RGB")
    path = Path(payload)
    with Image.open(path) as image:
        normalized = ImageOps.exif_transpose(image)
        return normalized.convert("RGB")


@dataclass(frozen=True)
class Refusal:
    """What ``generate`` returns in place of an image that the model's provider refused to make.

    Only for a request the provider itself declined (content policy, safety filter) and says so in its reply. A
    request that failed (rate limit, timeout, server error) is not a refusal: retry it and raise if it keeps failing.

    The run goes on without the image: none is written for the request, ``gen/refusals.jsonl`` records it with
    ``reason`` (the provider's own words or code), and evaluation finds the image missing.
    """

    reason: str


@dataclass
class Instance:
    """Generation request with prompt and output path in ``arguments`` and optional edit sources.

    ``metadata`` carries identifiers and a per-request seed; ``resps`` stores model responses.
    """

    request_type: GenerationRequestType = "generate_image"
    arguments: tuple[Any, ...] = ()
    conditioning_images: tuple[ConditioningImage, ...] = ()
    idx: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    resps: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.arguments, tuple):
            self.arguments = (self.arguments,)
        if not isinstance(self.conditioning_images, tuple):
            self.conditioning_images = tuple(self.conditioning_images)

    @property
    def prompt(self) -> str:
        return str(self.arguments[0])

    @property
    def save_path(self) -> str:
        if len(self.arguments) >= 2:
            return str(self.arguments[1])
        value = self.metadata.get("save_path")
        if value is None:
            raise ValueError("Instance.save_path is missing in both arguments and metadata")
        return str(value)

    @property
    def prompt_id(self) -> str:
        value = self.metadata.get("prompt_id")
        if value is None and len(self.arguments) >= 3:
            value = self.arguments[2]
        return "" if value is None else str(value)

    @property
    def sample_index(self) -> int:
        value = self.metadata.get("sample_index")
        if value is None and len(self.arguments) >= 4:
            value = self.arguments[3]
        return int(value) if value is not None else 0

    @property
    def seed(self) -> int | None:
        """Per-request seed (``generation.seed + sample_index``), or ``None``.

        Seed a generator per request to keep results independent of batch composition.
        """
        value = self.metadata.get("seed")
        return None if value is None else int(value)

    @property
    def subset(self) -> str | None:
        value = self.metadata.get("subset")
        if value is None and len(self.arguments) >= 5:
            value = self.arguments[4]
        return None if value is None else str(value)

    @property
    def primary_conditioning_image(self) -> str | Image.Image | None:
        if not self.conditioning_images:
            return None
        return self.conditioning_images[0].image

    @classmethod
    def from_generation(
        cls,
        prompt: str,
        save_path: str,
        prompt_id: str,
        sample_index: int,
        subset: str | None,
        idx: int,
        benchmark: str,
        request_type: GenerationRequestType = "generate_image",
        conditioning_images: tuple[ConditioningImage, ...] = (),
        metadata: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> Instance:
        arguments = (
            prompt,
            save_path,
            prompt_id,
            sample_index,
            subset,
        )
        payload = {
            "benchmark": benchmark,
            "prompt_id": prompt_id,
            "sample_index": sample_index,
            "subset": subset,
            "save_path": save_path,
        }
        if metadata:
            payload.update(metadata)
        payload["seed"] = seed  # after the item metadata, so a document field named "seed" cannot replace it
        return cls(
            request_type=request_type,
            arguments=arguments,
            conditioning_images=conditioning_images,
            idx=idx,
            metadata=payload,
        )


class BaseImageModel(abc.ABC):
    """Base class for image adapters registered with ``@register_image_model``.

    Implement ``generate`` to return one PIL image per request (or a ``Refusal`` for a request the provider
    declined); ``conditioning_images`` signals editing.
    """

    # Shared YAML dtype map, initialized on subclassing to defer the torch import.
    _DTYPE_MAP: ClassVar[dict[str, Any]] = {}
    # The constructor options that carry requests and cannot change an image (an API adapter's timeout, retries,
    # concurrency): a resumed run may set them differently and keeps its images.
    transport_settings: ClassVar[frozenset[str]] = frozenset()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not BaseImageModel._DTYPE_MAP:
            import torch
            BaseImageModel._DTYPE_MAP.update({
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32,
            })

    def __init__(self, model_name: str, model_path: str) -> None:
        self.model_name = str(model_name)
        self.model_path = str(model_path)

    @abc.abstractmethod
    def generate(self, requests: list[Instance]) -> list[Image.Image | Refusal]:
        """Unified generation: handles both text-to-image and image editing."""

    def close(self) -> None:
        """Optional cleanup hook for model runtimes with background resources."""

    def _setup_distributed(self, device: str = "auto") -> Any:
        """Set ``self.device`` for this Accelerate process and return its ``Accelerator``.

        Multi-process runs bind each rank to its local GPU.
        """
        import torch
        from accelerate import Accelerator

        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            self.device = f"cuda:{accelerator.local_process_index}"
            torch.cuda.set_device(accelerator.local_process_index)
        else:
            token = str(device).strip().lower()
            self.device = ("cuda" if torch.cuda.is_available() else "cpu") if token in {"", "auto"} else device
        return accelerator
