"""Any diffusers modular pipeline (``ModularPipeline``) as a text-to-image model, configured in YAML only.

Some models have no classic pipeline class in diffusers and load from a ``modular_model_index.json`` instead
(FLUX.3, MiniMax-H3-Image):

    generation:
      model_name: my_model                # names the run bundle
      model_path: org/model-on-the-hub
      adapter: modular_diffusers
      dtype: bfloat16
      component_dtypes: {vae: float32}    # exceptions to dtype, by component name
      remove_blocks: [prompt_upsampler]   # top-level blocks to leave out; their components are not loaded
      width: 1024
      height: 1024

Generation settings the pipeline's blocks do not take are ignored; ``diffusers_kwargs`` pass through. Modular blocks
read one prompt per call, so every request is its own call.
"""

from __future__ import annotations

from typing import Any

import diffusers
import torch
from diffusers import ComponentsManager, ModularPipeline
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model
from img_eval.models._diffusers import warn_unused_settings


def _access_denied(exc: BaseException | None) -> bool:
    """Whether the Hub answered 401 or 403 somewhere in the chain of causes (a gated or private repository)."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if getattr(getattr(exc, "response", None), "status_code", None) in (401, 403):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _load_pipeline(model_path: str, manager: Any | None, trust_remote_code: bool) -> Any:
    try:
        return ModularPipeline.from_pretrained(
            model_path, components_manager=manager, trust_remote_code=True if trust_remote_code else None
        )
    except (AttributeError, ImportError) as exc:
        # The repository names pipeline or block classes that this diffusers release does not have.
        raise RuntimeError(
            f"diffusers {diffusers.__version__} cannot build the modular pipeline of {model_path} ({exc}). "
            "A model released after this diffusers version needs a newer one: pip install -U diffusers"
        ) from exc
    except OSError as exc:
        # diffusers reports a repository it may not read as one without a pipeline config.
        if _access_denied(exc):
            raise RuntimeError(
                f"The Hub denied access to {model_path} (gated or private repository): accept the license on its "
                "model card and run `hf auth login`"
            ) from exc
        raise


@register_image_model("modular_diffusers")
class ModularPipelineModel(BaseImageModel):
    """A diffusers ``ModularPipeline`` loaded with ``from_pretrained`` and ``load_components``."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        device: str = "auto",
        dtype: str = "bfloat16",
        component_dtypes: dict[str, str] | None = None,
        remove_blocks: list[str] | None = None,
        trust_remote_code: bool = False,
        pipeline_load_kwargs: dict[str, Any] | None = None,
        model_cpu_offload: bool = False,
        generator_device: str | None = None,
        width: int | None = None,
        height: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        negative_prompt: str | None = None,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)
        self._setup_distributed(device)

        # Offloading keeps the components on the CPU and moves each to the GPU when a block runs it, making room by
        # moving others back: for models whose components do not fit on the GPU together.
        manager = None
        if model_cpu_offload:
            manager = ComponentsManager()
            manager.enable_auto_cpu_offload(device=self.device)

        pipeline = _load_pipeline(model_path, manager, trust_remote_code)
        if remove_blocks:
            blocks = pipeline.blocks
            unknown = [name for name in remove_blocks if name not in blocks.sub_blocks]
            if unknown:
                raise ValueError(
                    f"{model_name}: remove_blocks names {unknown}, but the pipeline's blocks are "
                    f"{list(blocks.sub_blocks)}"
                )
            for name in remove_blocks:
                blocks.sub_blocks.pop(name)
            pipeline = blocks.init_pipeline(model_path, components_manager=manager)

        dtypes = {"default": self._DTYPE_MAP[dtype]}
        dtypes.update({name: self._DTYPE_MAP[value] for name, value in (component_dtypes or {}).items()})
        to_load = [
            name
            for name in pipeline.pretrained_component_names
            if pipeline.get_component_spec(name).pretrained_model_name_or_path
        ]
        pipeline.load_components(dtype=dtypes, **dict(pipeline_load_kwargs or {}))
        # load_components only warns about a component it could not load; the run would fail at the first image.
        failed = [name for name in to_load if getattr(pipeline, name, None) is None]
        if failed:
            raise RuntimeError(
                f"{model_name}: the components {failed} of {model_path} did not load (see the warnings above; a gated "
                "repository needs `hf auth login`, a new model a newer diffusers or transformers)"
            )
        if manager is None:
            pipeline.to(self.device)
        pipeline.set_progress_bar_config(disable=True)
        self.pipeline = pipeline
        self._input_names = set(pipeline.blocks.input_names)

        self.generator_device = generator_device or self.device
        self.width = width
        self.height = height
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.negative_prompt = negative_prompt
        self.diffusers_kwargs = dict(diffusers_kwargs or {})
        warn_unused_settings(self, type(self.pipeline).__name__, self._input_names, {
            "width": width, "height": height, "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale, "negative_prompt": negative_prompt,
        })

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if any(r.conditioning_images for r in requests):
            raise ValueError(f"{self.model_name} (modular_diffusers) does not support image editing")
        settings = {
            "width": self.width,
            "height": self.height,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "negative_prompt": self.negative_prompt,
        }
        images: list[Image.Image] = []
        for r in requests:
            call_kwargs = {key: value for key, value in settings.items() if value is not None}
            call_kwargs = {key: value for key, value in call_kwargs.items() if key in self._input_names}
            call_kwargs.update(self.diffusers_kwargs)
            if "generator" in self._input_names and "generator" not in call_kwargs and r.seed is not None:
                call_kwargs["generator"] = torch.Generator(device=self.generator_device).manual_seed(int(r.seed))
            outputs = self.pipeline(prompt=r.prompt, output="images", **call_kwargs)
            if not isinstance(outputs, list | tuple) or len(outputs) != 1:
                raise RuntimeError(f"Pipeline returned {outputs!r} instead of one image for one request")
            images.append(outputs[0])
        return images
