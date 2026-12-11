"""HiDream-ai image models (I1 T2I, O1 reasoning T2I + edit)."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import torch
from diffusers.pipelines.hidream_image.pipeline_hidream_image import HiDreamImagePipeline
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, load_rgb_image
from img_eval.inference.registry import register_image_model
from img_eval.models._diffusers import add_request_generators, warn_unused_settings


def _hidream_variant(model_path: str) -> str:
    p = model_path.lower()
    if "hidream-o1" in p:
        return "o1"
    return "i1"  # HiDream-I1-Full / Dev / Fast


@register_image_model("hidream")
class HiDreamModel(BaseImageModel):
    """HiDream-ai adapter (I1 T2I / O1 reasoning T2I + edit)."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        repo_path: str | None = None,  # required for o1
        device: str = "auto",
        dtype: str = "auto",
        device_map: Any | None = None,
        pipeline_load_kwargs: dict[str, Any] | None = None,
        model_cpu_offload: bool = False,
        sequential_cpu_offload: bool = False,
        attention_slicing: bool = False,
        vae_slicing: bool = False,
        # I1 and O1 (negative_prompt: I1 only)
        width: int | None = None,
        height: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        negative_prompt: str | None = None,
        # O1 only
        model_type: str = "full",  # "full" | "dev"
        keep_original_aspect: bool = True,
        noise_scale_start: float = 7.5,
        noise_scale_end: float = 7.5,
        noise_clip_std: float = 2.5,
        shift: float | None = None,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        accelerator = self._setup_distributed(device)
        if accelerator.num_processes > 1 and device_map is None:
            device_map = "cuda"

        self._variant = _hidream_variant(model_path)
        self.diffusers_kwargs = dict(diffusers_kwargs or {})

        load_kwargs = dict(pipeline_load_kwargs or {})
        load_kwargs["dtype"] = self._DTYPE_MAP.get(dtype, torch.bfloat16)
        if device_map is not None:
            load_kwargs["device_map"] = device_map

        if self._variant == "i1":
            # I1 HF repos declare text_encoder_4/tokenizer_4 but don't ship them; load Llama-3.1 separately.
            from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
            llama_id = "meta-llama/Llama-3.1-8B-Instruct"
            text_encoder_4 = LlamaForCausalLM.from_pretrained(
                llama_id, dtype=load_kwargs["dtype"], output_hidden_states=True,
            ).to(self.device)
            tokenizer_4 = PreTrainedTokenizerFast.from_pretrained(llama_id)
            self.pipeline = HiDreamImagePipeline.from_pretrained(
                model_path, text_encoder_4=text_encoder_4, tokenizer_4=tokenizer_4, **load_kwargs,
            )
        else:  # o1
            from img_eval.models._transformers5_compat import (
                install_all,
                keep_init_buffers,
                patch_vendored_rope_class,
                restore_init_buffers,
            )
            install_all()

            if repo_path is None:
                raise ValueError("hidream.repo_path is required for HiDream-O1-Image")
            repo_dir = Path(repo_path).expanduser().resolve()
            if not repo_dir.is_dir():
                raise ValueError(
                    f"hidream.repo_path must be an existing directory: {repo_dir}. "
                    "Setup: git clone https://github.com/HiDream-ai/HiDream-O1-Image to this path "
                    "(only needed for HiDream-O1-Image variants)."
                )
            from img_eval.models._repo_path import inject_repo_path
            inject_repo_path("hidream", repo_dir)
            from transformers import AutoProcessor as _AutoProcessor  # type: ignore
            # isort: split

            from models.pipeline import DEFAULT_TIMESTEPS as _hidream_o1_timesteps  # type: ignore
            from models.pipeline import generate_image as _hidream_o1_generate  # type: ignore
            from models.qwen3_vl_transformers import Qwen3VLForConditionalGeneration  # type: ignore
            from models.qwen3_vl_transformers import Qwen3VLTextRotaryEmbedding as _RopeCls  # type: ignore
            from models.qwen3_vl_transformers import Qwen3VLVisionRotaryEmbedding as _VisionRopeCls  # type: ignore

            patch_vendored_rope_class(_RopeCls)
            # Transformers 5 leaves vendored vision rotary buffers uninitialized during meta loading.
            # Recompute them so edit conditioning uses valid image positions.
            keep_init_buffers(_VisionRopeCls)
            # With a device_map (num_gpu > 1 sets "cuda") the loader places the model; without one it stays on CPU.
            o1_load_kwargs = {"device_map": device_map} if device_map is not None else {}
            self._o1_model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path, dtype=load_kwargs["dtype"], **o1_load_kwargs
            )
            restore_init_buffers(self._o1_model, load_kwargs["dtype"])
            if device_map is None:
                self._o1_model = self._o1_model.to(self.device)
            self._o1_model.eval()
            self._o1_processor = _AutoProcessor.from_pretrained(model_path)
            self._o1_generate = _hidream_o1_generate
            self._o1_default_timesteps = _hidream_o1_timesteps
            self.pipeline = self._o1_model

        if self._variant != "o1":
            self._pipeline_call_params = set(inspect.signature(self.pipeline.__call__).parameters)
        else:
            self._pipeline_call_params = set()

        if model_cpu_offload and sequential_cpu_offload:
            sequential_cpu_offload = False
        if model_cpu_offload and hasattr(self.pipeline, "enable_model_cpu_offload"):
            self.pipeline.enable_model_cpu_offload(device=self.device)
        elif sequential_cpu_offload and hasattr(self.pipeline, "enable_sequential_cpu_offload"):
            self.pipeline.enable_sequential_cpu_offload(device=self.device)
        elif device_map is None and self._variant == "i1":
            self.pipeline.to(self.device)
        if attention_slicing and hasattr(self.pipeline, "enable_attention_slicing"):
            self.pipeline.enable_attention_slicing()
        if vae_slicing and hasattr(self.pipeline, "enable_vae_slicing"):
            self.pipeline.enable_vae_slicing()
        if hasattr(self.pipeline, "set_progress_bar_config"):
            self.pipeline.set_progress_bar_config(disable=True)

        self.width = width
        self.height = height
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.negative_prompt = negative_prompt
        if self._variant == "i1":
            pipeline_name, accepted = type(self.pipeline).__name__, self._pipeline_call_params
        else:  # upstream's generate_image has no negative prompt
            pipeline_name, accepted = "HiDream-O1-Image", {"width", "height", "num_inference_steps", "guidance_scale"}
        warn_unused_settings(self, pipeline_name, accepted, {
            "width": width, "height": height, "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale, "negative_prompt": negative_prompt,
        })

        # O1-specific defaults
        is_full = str(model_type).strip().lower() == "full"
        self.model_type = "full" if is_full else "dev"
        if self._variant == "o1":
            if self.guidance_scale is None:
                self.guidance_scale = 5.0 if is_full else 0.0
            if self.num_inference_steps is None:
                self.num_inference_steps = 50 if is_full else 28
            self.shift = float(shift) if shift is not None else (3.0 if is_full else 1.0)
        self.keep_original_aspect = bool(keep_original_aspect)
        self.noise_scale_start = float(noise_scale_start)
        self.noise_scale_end = float(noise_scale_end)
        self.noise_clip_std = float(noise_clip_std)

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []

        is_edit = any(r.conditioning_images for r in requests)

        if self._variant == "i1":
            if is_edit:
                raise ValueError("hidream I1 does not support image editing — use HiDream-ai/HiDream-O1-Image")
            base = {
                "prompt": [r.prompt for r in requests],
                "width": self.width,
                "height": self.height,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
                "negative_prompt": self.negative_prompt,
            }
            call_kwargs = {k: v for k, v in base.items() if v is not None and k in self._pipeline_call_params}
            call_kwargs.update(self.diffusers_kwargs)
            if "num_images_per_prompt" in self._pipeline_call_params:
                call_kwargs["num_images_per_prompt"] = 1
            add_request_generators(call_kwargs, self._pipeline_call_params, requests, self.device)
            images = list(self.pipeline(**call_kwargs).images)

        else:  # o1
            if len(requests) != 1:
                raise ValueError(f"hidream O1 supports batch_size=1, got {len(requests)} requests")
            request = requests[0]
            ref_images = None
            if request.conditioning_images:
                source = request.primary_conditioning_image
                if source is None:
                    raise ValueError(
                        f"Edit request missing conditioning image for prompt_id={request.prompt_id or request.idx}"
                    )
                ref_images = [load_rgb_image(source)]

            import tempfile
            ref_image_paths = []
            if ref_images is not None:
                for r in ref_images:
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                        r.save(tmp.name)
                        ref_image_paths.append(tmp.name)

            call_kwargs = dict(
                ref_image_paths=ref_image_paths if ref_image_paths else None,
                height=self.height,
                width=self.width,
                num_inference_steps=int(self.num_inference_steps),
                guidance_scale=float(self.guidance_scale),
                shift=self.shift,
                seed=32 if request.seed is None else request.seed,  # 32: upstream's default
                noise_scale_start=self.noise_scale_start,
                noise_scale_end=self.noise_scale_end,
                noise_clip_std=self.noise_clip_std,
                keep_original_aspect=self.keep_original_aspect,
            )
            if self.model_type == "dev":
                call_kwargs["scheduler_name"] = "flash"
                call_kwargs["timesteps_list"] = self._o1_default_timesteps
            call_kwargs.update(self.diffusers_kwargs)
            result = self._o1_generate(self._o1_model, self._o1_processor, request.prompt, **call_kwargs)
            if hasattr(result, "images"):
                images = [result.images[0]]
            elif isinstance(result, (list, tuple)):
                images = [result[0]]
            else:
                images = [result]
            import os as _os
            for p in ref_image_paths:
                if _os.path.exists(p):
                    _os.unlink(p)

        if len(images) != len(requests):
            raise RuntimeError(f"Pipeline returned {len(images)} images for {len(requests)} requests")
        return images
