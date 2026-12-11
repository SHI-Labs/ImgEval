"""Step1X-Edit (StepFun) — v1.1 image editing via the official GitHub ImageGenerator."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, load_rgb_image
from img_eval.inference.registry import register_image_model


def _ensure_single_proc_dist_env() -> None:
    import torch.distributed as _dist
    if _dist.is_initialized():
        return
    for k, v in (("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0"), ("TORCHELASTIC_RUN_ID", "step1x_edit")):
        os.environ.setdefault(k, v)


def _wrap_init_process_group_idempotent():
    """Reuse an Accelerate process group or an in-memory store for a single process.

    Step1X initializes a group on import; a fixed TCP port can collide with other runs.
    """
    import torch.distributed as _dist
    _orig = _dist.init_process_group

    def _safe(*args, **kwargs):
        if _dist.is_initialized():
            return None
        if int(os.environ.get("WORLD_SIZE", "1")) == 1:
            backend = args[0] if args else kwargs.get("backend")
            return _orig(backend=backend, store=_dist.HashStore(), rank=0, world_size=1)
        return _orig(*args, **kwargs)

    _dist.init_process_group = _safe
    return _orig


def _tokenize_text_only_calls(processor: Any) -> None:
    """Make ``processor(text=..., images=None, videos=None)`` tokenize the text as it is.

    Step1X-Edit tokenizes pieces of an already templated prompt, image placeholders included, without images. The
    Qwen2.5-VL processor passed such text to its tokenizer up to transformers 5.22; from 5.23 it raises ("Found 1
    <|image_pad|> tokens in the text but no images were passed").
    """

    class TextOnlyToTokenizer(type(processor)):  # type: ignore[misc]
        def __call__(self, images: Any = None, text: Any = None, videos: Any = None, **kwargs: Any) -> Any:
            if text is not None and images is None and videos is None:
                return self.tokenizer(text, **kwargs)
            return super().__call__(images=images, text=text, videos=videos, **kwargs)

    processor.__class__ = TextOnlyToTokenizer


@register_image_model("step1x_edit")
class Step1XEditModel(BaseImageModel):
    """Step1X-Edit v1.1 adapter (via the official GitHub ImageGenerator)."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        repo_path: str,
        qwen2vl_path: str | None = None,
        device: str = "auto",
        dtype: str = "bfloat16",
        version: str = "v1.1",
        num_inference_steps: int = 28,
        cfg_guidance: float = 6.0,
        size_level: int = 1024,
        offload: bool = False,
        quantized: bool = False,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        # Reject v1.2 to avoid installing a third-party diffusers fork into site-packages at runtime.
        if str(version).lower() not in {"v1.1", "v1p1"}:
            raise ValueError(
                f"step1x_edit version={version!r} is not supported (only v1.1). "
                "v1.2 would need a third-party fork of diffusers installed into site-packages."
            )

        self._setup_distributed(device)

        from img_eval.models._transformers5_compat import install_all
        install_all()

        torch_dtype = self._DTYPE_MAP.get(dtype, torch.bfloat16)

        repo_dir = Path(repo_path).expanduser().resolve()
        if not repo_dir.is_dir():
            raise ValueError(
                f"step1x_edit.repo_path must be an existing directory: {repo_dir}. "
                "Setup: git clone https://github.com/stepfun-ai/Step1X-Edit to this path, "
                "then download weights (step1x-edit-v1p1-official.safetensors + vae.safetensors + Qwen2.5-VL-7B) "
                "to model_path."
            )
        from img_eval.models._repo_path import inject_repo_path
        inject_repo_path("step1x_edit", repo_dir)

        _ensure_single_proc_dist_env()
        _orig_ipg = _wrap_init_process_group_idempotent()
        try:
            from inference import ImageGenerator  # type: ignore
        finally:
            import torch.distributed as _dist
            _dist.init_process_group = _orig_ipg

        model_dir = Path(model_path).expanduser().resolve()
        if not model_dir.is_dir():
            raise ValueError(f"step1x_edit.model_path must be a directory: {model_dir}")
        ae_path = model_dir / "vae.safetensors"
        dit_path = model_dir / "step1x-edit-v1p1-official.safetensors"
        qwen_path = qwen2vl_path or str(model_dir / "Qwen2.5-VL-7B-Instruct")
        if not Path(qwen_path).exists():
            qwen_path = "Qwen/Qwen2.5-VL-7B-Instruct"

        self._pipeline = ImageGenerator(
            dit_path=str(dit_path),
            ae_path=str(ae_path),
            qwen2vl_model_path=str(qwen_path),
            max_length=640,
            dtype=torch_dtype,
            quantized=quantized,
            offload=offload,
            lora=None,
            mode="flash",
            version="v1.1",
            device=self.device,
        )
        processor = getattr(getattr(self._pipeline, "llm_encoder", None), "processor", None)
        if processor is not None:
            _tokenize_text_only_calls(processor)

        self.num_inference_steps = int(num_inference_steps)
        self.cfg_guidance = float(cfg_guidance)
        self.size_level = int(size_level)
        self.gen_kwargs = dict(diffusers_kwargs or {})

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if len(requests) != 1:
            raise ValueError(f"step1x_edit supports batch_size=1, got {len(requests)}")

        request = requests[0]
        ref_image = None
        if request.conditioning_images:
            source = request.primary_conditioning_image
            if source is None:
                raise ValueError(
                    f"Edit request missing conditioning image for prompt_id={request.prompt_id or request.idx}"
                )
            ref_image = load_rgb_image(source)

        images = self._pipeline.generate_image(
            prompt=request.prompt,
            negative_prompt="",
            ref_images=ref_image,
            num_steps=self.num_inference_steps,
            cfg_guidance=self.cfg_guidance,
            seed=request.seed or 0,
            num_samples=1,
            size_level=self.size_level,
            **self.gen_kwargs,
        )
        if isinstance(images, list):
            return [images[0]]
        return [images]
