"""OmniGen v1 + v2 (VectorSpaceLab / BAAI) — unified T2I + edit + in-context generation."""

from __future__ import annotations

import inspect
import logging
import warnings
from pathlib import Path
from typing import Any

import torch
from diffusers.pipelines.omnigen.pipeline_omnigen import OmniGenPipeline
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, load_rgb_image
from img_eval.inference.registry import register_image_model
from img_eval.models._diffusers import add_request_generators, cached_snapshot_when_offline, warn_unused_settings

logger = logging.getLogger(__name__)


_IMAGE_PLACEHOLDER = "<img><|image_1|></img>"


def _omnigen_variant(model_path: str) -> str:
    return "v2" if "omnigen2" in model_path.lower() else "v1"


def _maybe_prepend_image_placeholder(prompt: str) -> str:
    return prompt if _IMAGE_PLACEHOLDER in prompt or "<|image_" in prompt else f"{_IMAGE_PLACEHOLDER} {prompt}"


def _load_omnigen2_lora(pipeline, lora_repo: str) -> None:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    path = hf_hub_download(repo_id=lora_repo, filename="pytorch_lora_weights.safetensors")
    sd = load_file(path)
    if any(k.startswith("transformer.") for k in sd):
        sd = {k[len("transformer."):]: v for k, v in sd.items() if k.startswith("transformer.")}
    type(pipeline).load_lora_into_transformer(
        state_dict=sd, transformer=pipeline.transformer, adapter_name="editscore7b",
    )


@register_image_model("omnigen")
class OmniGenModel(BaseImageModel):
    """OmniGen v1 / v2 adapter (T2I + image-conditioned edit + in-context)."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        repo_path: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        device_map: Any | None = None,
        trust_remote_code: bool = False,
        pipeline_load_kwargs: dict[str, Any] | None = None,
        model_cpu_offload: bool = False,
        sequential_cpu_offload: bool = False,
        attention_slicing: bool = False,
        vae_slicing: bool = False,
        width: int | None = None,
        height: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        text_guidance_scale: float | None = None,
        img_guidance_scale: float | None = None,
        image_guidance_scale: float | None = None,
        max_input_image_size: int | None = None,
        negative_prompt: str | None = None,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        accelerator = self._setup_distributed(device)
        if accelerator.num_processes > 1:
            device_map = "cuda"

        self._variant = _omnigen_variant(model_path)

        load_kwargs = dict(pipeline_load_kwargs or {})
        load_kwargs["dtype"] = self._DTYPE_MAP.get(dtype, torch.bfloat16)
        if device_map is not None:
            load_kwargs["device_map"] = device_map

        # OmniGen2 LoRA repos (EditScore7B, EditScore7B-v1.1, OmniGen2-RL) ship only
        # pytorch_lora_weights.safetensors; load the base v2 then apply the LoRA.
        editscore_lora_repo = None
        mp_lower = model_path.lower()
        if "editscore" in mp_lower or mp_lower.endswith("omnigen2-rl"):
            editscore_lora_repo = model_path
            model_path = "OmniGen2/OmniGen2"
            self._variant = "v2"

        if self._variant == "v1":
            self.pipeline = OmniGenPipeline.from_pretrained(model_path, **load_kwargs)
        else:
            if repo_path is None:
                raise ValueError(
                    "omnigen v2 requires `repo_path` pointing at a local clone of "
                    "https://github.com/VectorSpaceLab/OmniGen2"
                )
            repo_dir = Path(repo_path).expanduser().resolve()
            if not repo_dir.is_dir():
                raise ValueError(
                    f"omnigen.repo_path must be an existing directory: {repo_dir}. "
                    "Setup: git clone https://github.com/VectorSpaceLab/OmniGen2 to this path "
                    "(only needed for OmniGen2 variants)."
                )
            from img_eval.models._repo_path import inject_repo_path
            inject_repo_path("omnigen", repo_dir)
            # Upstream's fused RMSNorm is a Triton kernel that picks its configuration by timing candidates on the
            # first call, so one seed draws one of several image sets. Upstream falls back to torch.nn.RMSNorm when
            # it finds no triton; its modules decide when they are first imported, so they are told so here.
            from omnigen2.utils import import_utils as omnigen2_import_utils  # type: ignore
            omnigen2_import_utils._triton_available = False
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Cannot import triton")  # upstream's advice to install it
                from omnigen2.models.transformers.transformer_omnigen2 import (  # type: ignore
                    OmniGen2Transformer2DModel,
                )
                from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline  # type: ignore
            if trust_remote_code:
                logger.warning("trust_remote_code=True for omnigen v2 (model_path=%s)", model_path)
                load_kwargs["trust_remote_code"] = True
            self.pipeline = OmniGen2Pipeline.from_pretrained(model_path, **load_kwargs)
            # The transformer's weights are sharded: by repository id, diffusers needs the Hub to list the shards.
            self.pipeline.transformer = OmniGen2Transformer2DModel.from_pretrained(
                cached_snapshot_when_offline(model_path, load_kwargs), subfolder="transformer",
                dtype=load_kwargs.get("dtype"),
            )
            fused = sorted({
                type(module).__name__
                for module in self.pipeline.transformer.modules()
                if ".triton." in type(module).__module__
            })
            if fused:
                raise RuntimeError(
                    f"omnigen: the OmniGen2 transformer was built with Triton modules ({', '.join(fused)}), whose "
                    "kernels make repeated runs differ; its modules were imported before this adapter was built"
                )
            if not omnigen2_import_utils.is_flash_attn_available():
                # Upstream then swaps its attention processor and its SwiGLU for plain torch ones, without a word.
                processors = sorted({
                    type(module.processor).__name__
                    for module in self.pipeline.transformer.modules()
                    if hasattr(module, "processor")
                })
                logger.warning(
                    "omnigen: flash-attn cannot be imported, so OmniGen2 runs %s and its own SwiGLU in place of the "
                    "flash-attn ones: the images differ from those drawn with flash-attn",
                    ", ".join(processors) or "its fallback attention",
                )
            self.pipeline = self.pipeline.to(self.device)
            self.pipeline.transformer = self.pipeline.transformer.to(self.device)

            if editscore_lora_repo is not None:
                _load_omnigen2_lora(self.pipeline, editscore_lora_repo)

        self._pipeline_call_params = set(inspect.signature(self.pipeline.__call__).parameters)

        if model_cpu_offload:
            self.pipeline.enable_model_cpu_offload(device=self.device)
        elif sequential_cpu_offload:
            self.pipeline.enable_sequential_cpu_offload(device=self.device)
        elif device_map is None:
            self.pipeline.to(self.device)
        if attention_slicing:
            self.pipeline.enable_attention_slicing()
        if vae_slicing:
            self.pipeline.enable_vae_slicing()
        self.pipeline.set_progress_bar_config(disable=True)

        self.width = width
        self.height = height
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.text_guidance_scale = text_guidance_scale
        self.img_guidance_scale = img_guidance_scale
        self.image_guidance_scale = image_guidance_scale
        self.max_input_image_size = max_input_image_size
        # OmniGen v1 and OmniGen2 name their guidance scales differently and each takes only its own.
        warn_unused_settings(self, type(self.pipeline).__name__, self._pipeline_call_params, {
            "width": width, "height": height, "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale, "text_guidance_scale": text_guidance_scale,
            "img_guidance_scale": img_guidance_scale, "image_guidance_scale": image_guidance_scale,
            "max_input_image_size": max_input_image_size, "negative_prompt": negative_prompt,
        })
        # OmniGen2 README recommends this negative_prompt boilerplate by default.
        if self._variant == "v2" and negative_prompt is None:
            negative_prompt = "blurry, low quality, text, watermark"
        self.negative_prompt = negative_prompt
        self.diffusers_kwargs = dict(diffusers_kwargs or {})

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []

        is_edit = any(r.conditioning_images for r in requests)
        source_images: list[Image.Image] = []
        if is_edit:
            for r in requests:
                if r.primary_conditioning_image is None:
                    raise ValueError(f"Edit request missing conditioning image for prompt_id={r.prompt_id or r.idx}")
                source_images.append(load_rgb_image(r.primary_conditioning_image))

        if self._variant == "v1":
            prompts = [
                (_maybe_prepend_image_placeholder(r.prompt) if is_edit else r.prompt) for r in requests
            ]
            base: dict[str, Any] = {
                "prompt": prompts,
                "input_images": [[img] for img in source_images] if is_edit else None,
                "width": self.width,
                "height": self.height,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
                "img_guidance_scale": self.img_guidance_scale,
                "max_input_image_size": self.max_input_image_size,
            }
        else:
            base = {
                "prompt": [r.prompt for r in requests],
                "input_images": [[img] for img in source_images] if is_edit else None,
                "width": self.width,
                "height": self.height,
                "num_inference_steps": self.num_inference_steps,
                "text_guidance_scale": self.text_guidance_scale,
                "image_guidance_scale": self.image_guidance_scale,
                "negative_prompt": self.negative_prompt,
            }

        call_kwargs = {k: v for k, v in base.items() if v is not None and k in self._pipeline_call_params}
        call_kwargs.update(self.diffusers_kwargs)
        if "num_images_per_prompt" in self._pipeline_call_params:
            call_kwargs["num_images_per_prompt"] = 1

        add_request_generators(call_kwargs, self._pipeline_call_params, requests, self.device)
        images = list(self.pipeline(**call_kwargs).images)
        if len(images) != len(requests):
            raise RuntimeError(f"Pipeline returned {len(images)} images for {len(requests)} requests")
        return images
