# Adding a Model Adapter

## Overview

Model adapters live in `src/img_eval/models/` and need no wiring: a run imports only the file whose `@register_image_model("<name>")` matches `generation.model_name` (found by scanning the sources), so a missing dependency of one adapter never affects the others. Each adapter is a single `.py` file that:

1. Subclasses `BaseImageModel`
2. Registers itself with `@register_image_model("name")`
3. Implements exactly two methods: `__init__` and `generate`

Copy `examples/model.py` as a starting point.

## Diffusers pipelines: no code

A model that runs as a diffusers pipeline needs only a config. `adapter: diffusers` loads `pipeline_class` with `from_pretrained`:

```yaml
generation:
  model_name: my_model                 # names the run bundle
  model_path: org/my-model-diffusers
  adapter: diffusers
  pipeline_class: SanaPipeline         # a diffusers class name, or "my_package.pipeline:MyPipeline"
  dtype: bfloat16
  width: 1024
  height: 1024
  num_inference_steps: 20
  guidance_scale: 4.5
  diffusers_kwargs: {max_sequence_length: 300}   # passed to the pipeline call as they are
```

- Settings: `width`, `height`, `num_inference_steps`, `guidance_scale`, `true_cfg_scale`, `negative_prompt`. Those the pipeline's `__call__` does not take are dropped; a WARNING at model build names the ones the launch file sets.
- Loading and placement: `dtype`, `pipeline_load_kwargs` (e.g. `{variant: fp16}`), `device_map`, `model_cpu_offload`, `sequential_cpu_offload`, `attention_slicing`, `vae_slicing`.
- Editing: if the pipeline takes `image`, edit requests pass their source image as `image`, one request per call. Multi-reference pipelines such as Qwen-Image-Edit-Plus read a list of images as references for a single prompt. Set `edit_only: true` for edit pipelines that cannot run without an input image.

Nine built-in models are presets of this adapter (`src/img_eval/models/generic_diffusers.py`): `auraflow`, `cogview`, `ernie_image`, `firered_image_edit`, `kolors`, `krea`, `lumina_2`, `pixart` and `sana`. Each preset fixes the pipeline class (chosen from `model_path` where a family has several), the default dtype, and model-specific call defaults. Write an adapter class only when the model needs more, such as LoRA loading, prompt templates, or a non-diffusers runtime.

## Modular diffusers pipelines: no code

Some models have no classic pipeline class in diffusers and load as a `ModularPipeline` from the `modular_model_index.json` of their repository. `adapter: modular_diffusers` (`src/img_eval/models/modular_diffusers.py`) runs them for text-to-image:

```yaml
generation:
  model_name: my_model                 # names the run bundle
  model_path: org/my-modular-model
  adapter: modular_diffusers
  dtype: bfloat16
  component_dtypes: {vae: float32}     # exceptions to dtype, by component name
  remove_blocks: [prompt_upsampler]    # top-level blocks to leave out; their components are not loaded
  width: 1024
  height: 1024
  batch_size: 1                        # modular blocks read one prompt per call
```

- Settings: `width`, `height`, `num_inference_steps`, `guidance_scale`, `negative_prompt`. Those the pipeline's blocks do not take are dropped, with a WARNING at model build that names the ones the launch file sets; `diffusers_kwargs` pass as they are.
- Loading and placement: `dtype`, `component_dtypes`, `pipeline_load_kwargs` (passed to `load_components`, e.g. `{variant: fp16}`), `trust_remote_code` (for repositories that ship their own blocks), `model_cpu_offload` (components wait on the CPU and move to the GPU when a block runs them; for models whose components do not fit on the GPU together).
- `remove_blocks` drops optional top-level blocks before anything is loaded, such as a prompt upsampler that rewrites the prompt with a second language model.
- `generator_device: cpu` draws the starting noise on the CPU, for models that recommend it so that a seed gives the same noise on every machine.

`flux_3_image_klein.yaml` (FLUX.3) and `minimax_h3_image.yaml` (MiniMax-H3-Image) are configs of this adapter. For a model released after the installed diffusers, the adapter stops and says to upgrade diffusers.

## API models: no code

`adapter: openai_compatible` generates through an OpenAI-compatible images API (OpenAI, Azure OpenAI, or any server that implements `images.generate` / `images.edit`):

```yaml
generation:
  model_name: gpt_image_1              # names the run bundle
  model_path: gpt-image-1              # the API's model name
  adapter: openai_compatible
  base_url: https://api.openai.com/v1  # default: $OPENAI_BASE_URL / $OPENAI_API_BASE; the key comes from $OPENAI_API_KEY
  size: 1024x1024
  quality: high
  max_concurrent_requests: 8           # requests in flight per process; each is retried up to max_retries times
```

Edit requests go to `images.edit` with the source image as a PNG. `style` and `extra_body` are passed through. `response_format` (`b64_json` or `url`) is sent only when set, because GPT image models reject it (they always return base64); either kind of reply is decoded.

`model_name: gemini` generates with Google's Gemini image models through the Gemini API's own REST interface (`generateContent`; text-to-image only). `nano_banana.yaml` (Gemini 2.5 Flash Image) and `nano_banana_2.yaml` (Gemini 3.1 Flash Image) are its configs:

```yaml
generation:
  model_name: gemini
  model_path: gemini-3.1-flash-image   # the API's model name; the key comes from $GEMINI_API_KEY
  aspect_ratio: "1:1"                  # optional: 1:1 gives 1024x1024; without it the model chooses
  image_size: 2K                       # optional, for models that offer sizes
  max_concurrent_requests: 8           # each request is retried up to max_retries times
```

The Gemini API also has an OpenAI-compatible endpoint (`adapter: openai_compatible` with `base_url: https://generativelanguage.googleapis.com/v1beta/openai/`). It serves `gemini-2.5-flash-image` but not `gemini-3.1-flash-image`, and it answers a prompt the model declines with an empty reply instead of a reason, so the configs use `gemini`.

### Refused requests

A provider can refuse a prompt: its content policy or safety filter rejects it, or the model declines to draw it. Such a request yields no image and the run goes on; [config.md](config.md#refused-requests) says what the run records and how the missing image is scored. Only what the provider itself marks as refused counts:

- `openai_compatible`: an HTTP 400 error whose code is `moderation_blocked` or `content_policy_violation` (OpenAI's codes for a prompt its safety system blocks), or a successful reply that holds no image and no error (how Google's OpenAI-compatible endpoint answers a declined prompt).
- `gemini`: a reply without an image whose `promptFeedback.blockReason` is set, or whose `finishReason` is `NO_IMAGE`, `SAFETY`, `PROHIBITED_CONTENT`, `BLOCKLIST`, `SPII`, `RECITATION`, `IMAGE_SAFETY`, `IMAGE_PROHIBITED_CONTENT` or `IMAGE_RECITATION`. The Gemini image models answer `NO_IMAGE` to prompts their safety rules reject and also to prompts they do not read as a request for a picture (a statement, or an instruction to describe something). Requests ask for image output only, so the model cannot answer such a prompt in words instead.

A refused request is not sent again in the same run. Everything else is a failure, not a refusal: rate limits, timeouts, server errors, invalid requests, a reply with neither an image nor one of the marks above. A failed request is retried up to `max_retries` times, `retry_delay` seconds apart, and then stops the run, so an outage cannot turn into a benchmark with missing images.

An adapter of your own reports a refusal by returning `Refusal(reason)` (from `img_eval.inference.base`) in place of that request's image in `generate`'s output, with the provider's own code or message as `reason`; it raises for failures.

`timeout`, `max_retries`, `retry_delay` and `max_concurrent_requests` carry the requests and cannot change an image, so they are not among the settings a resumed run compares ([config.md](config.md#resuming)): changing them keeps the images. An adapter of your own names such settings in a class attribute, `transport_settings = frozenset({"timeout", ...})`.

## Minimal adapter

`src/img_eval/models/my_model.py`:

```python
"""My custom T2I model adapter."""

from __future__ import annotations

from typing import Any

import torch
from diffusers import DiffusionPipeline
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model
from img_eval.models._diffusers import (
    call_parameters,
    load_pipeline_kwargs,
    output_images,
    pipeline_call_kwargs,
    place_pipeline,
    warn_unused_settings,
)


@register_image_model("my_model")
class MyModel(BaseImageModel):
    def __init__(
        self,
        model_name: str,
        model_path: str,
        device: str = "auto",
        dtype: str = "auto",
        device_map: Any | None = None,
        pipeline_load_kwargs: dict[str, Any] | None = None,
        model_cpu_offload: bool = False,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 30,
        guidance_scale: float = 4.0,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)
        # Sets self.device (one GPU per Accelerate process) and the from_pretrained kwargs (dtype, device_map).
        load_kwargs, device_map = load_pipeline_kwargs(
            self, device=device, dtype=dtype, default_dtype=torch.float16, device_map=device_map,
            pipeline_load_kwargs=pipeline_load_kwargs,
        )
        self.pipeline = DiffusionPipeline.from_pretrained(model_path, **load_kwargs)
        place_pipeline(self.pipeline, self.device, device_map=device_map, model_cpu_offload=model_cpu_offload)
        self._pipeline_call_params = call_parameters(self.pipeline)

        self.width = width
        self.height = height
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.diffusers_kwargs = dict(diffusers_kwargs or {})
        # One WARNING that names the settings the launch file sets and this pipeline's call does not take.
        warn_unused_settings(self, type(self.pipeline).__name__, self._pipeline_call_params, {
            "width": width, "height": height, "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
        })

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        # Settings the pipeline does not accept (or that are None) are dropped; diffusers_kwargs pass through.
        # `requests` and `device` give every request a generator seeded with its own seed.
        call_kwargs = pipeline_call_kwargs(
            self._pipeline_call_params,
            {
                "prompt": [r.prompt for r in requests],
                "width": self.width,
                "height": self.height,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
            },
            self.diffusers_kwargs,
            requests=requests,
            device=self.device,
        )
        return output_images(self.pipeline(**call_kwargs), requests)
```

`img_eval.models._diffusers` holds the steps every built-in diffusers adapter shares (load kwargs, device placement and CPU offload, call-argument filtering and the warning for a setting it drops, per-request seeding, output check); use it so your adapter behaves like the others. For a pipeline that is not from diffusers, load it your own way and keep `_setup_distributed(device)` for `self.device`.

Then drop a launch config under `configs/models/my_model.yaml` and run `img_eval configs/models/my_model.yaml` — see [config.md](config.md) for the format.

## API reference

### BaseImageModel

```python
class BaseImageModel(abc.ABC):
    _DTYPE_MAP: ClassVar[dict[str, torch.dtype]]  # "float16"/"bfloat16"/"float32"
    transport_settings: ClassVar[frozenset[str]] = frozenset()  # options that cannot change an image (API adapters)
    def __init__(self, model_name: str, model_path: str) -> None: ...
    def _setup_distributed(self, device: str) -> Accelerator: ...  # sets self.device
    @abc.abstractmethod
    def generate(self, requests: list[Instance]) -> list[Image.Image | Refusal]: ...
    def close(self) -> None: ...  # optional cleanup
```

### Instance

| Property | Type | Description |
|----------|------|-------------|
| `prompt` | `str` | Text prompt |
| `prompt_id` | `str` | Unique prompt identifier |
| `sample_index` | `int` | Image index for this prompt |
| `seed` | `int \| None` | `generation.seed + sample_index`: seed this request's random draws with it |
| `save_path` | `str` | Target output file path |
| `subset` | `str \| None` | Benchmark subset |
| `conditioning_images` | `tuple[ConditioningImage, ...]` | Input images (edit only) |
| `primary_conditioning_image` | `str \| Image.Image \| None` | First conditioning image |

### `@register_image_model("name")`

Single canonical name, referenced as `generation.model_name` in YAML. Pass the name as a string literal: that is how a
run finds the adapter's file without importing the others.

## Conventions

- **Exactly two methods** on the class: `__init__` and `generate`. Shared logic goes in module-level `_`-prefixed functions. Optional `close()` only if you have background resources to release.
- **`generate()` contract**: take `list[Instance]`, return `list[Image.Image]` of the same length in the same order (an API adapter puts a `Refusal` in the place of an image its provider [refused](#refused-requests) to make). Handle empty input. Validate output length. Return images you will not modify afterwards: they are saved on a background thread while the next batch runs.
- **Multi-GPU**: `self._setup_distributed(device)` reads Accelerate state and sets `self.device` (`"cuda"` single, `"cuda:<local_rank>"` multi). CLI starts `num_gpu` Accelerate workers (`accelerate launch` with its own interpreter) when `general.num_gpu > 1`.
- **Config passthrough**: model configs are `extra="allow"`, so any unknown key under `generation:` is forwarded to `__init__`.
- **Seeds**: `generation.seed` is read by img_eval and not passed to `__init__`. Each request carries `request.seed` (`generation.seed + sample_index`), and img_eval seeds Python, NumPy and torch with the batch's first seed before calling `generate`. If your pipeline takes generators, pass one per request (`[torch.Generator(device=self.device).manual_seed(r.seed) for r in requests]`, or `request_generators` from `img_eval.models._diffusers`): an image's starting noise then depends on its own seed, not on the batch it shares (batched kernels can still change its pixels slightly). If its sampler takes a seed, pass `request.seed`. Never one fixed seed per call: the `images_per_prompt` samples of a prompt would be identical. img_eval also turns off PyTorch's cuDNN attention before generating (`torch.backends.cuda.enable_cudnn_sdp(False)`): its kernels over a KV cache can give different results on every call (e.g. on H100), so a model that samples tokens would not repeat with the same seed. Do not turn it back on in an adapter.

## Text-to-image vs editing

Branch on `request.conditioning_images`:

```python
def generate(self, requests):
    if not requests:
        return []
    is_edit = any(r.conditioning_images for r in requests)
    if is_edit:
        source_images = [load_rgb_image(r.primary_conditioning_image) for r in requests]
        images = list(self.edit_pipeline(
            prompt=[r.prompt for r in requests], image=source_images,
        ).images)
    else:
        images = list(self.pipeline(prompt=[r.prompt for r in requests]).images)
    return images
```

Models that don't support editing should reject conditioning explicitly:

```python
if any(r.conditioning_images for r in requests):
    raise ValueError("my_model does not support image editing")
```

For diffusers models, a lazy edit pipeline from `AutoPipelineForImage2Image.from_pipe(self.pipeline, dtype=...)` keeps memory shared between the two pipelines. Pass the dtype the pipeline was loaded with: `from_pipe` casts the shared model to float32 when given none (`edit_pipeline` in `img_eval.models._diffusers` does this).

Batching edits as above assumes one `image` per prompt. Multi-reference pipelines (Qwen-Image-Edit-Plus, FLUX.2) read an `image` list as references for every prompt in the call, so call them once per request.

## External adapter (out-of-tree)

Reference a class outside the repo with `adapter`:

```yaml
generation:
  model_name: my_model
  model_path: org/model
  adapter: my_package.my_module:MyModel
```

The class still must inherit from `BaseImageModel`.

## Reference adapter

`src/img_eval/models/flux.py` is a production adapter that exercises LoRA, multi-GPU, lazy edit pipeline, memory optimization, and safe parameter filtering.

## Built-in adapters

Each model below ships with a ready-to-run launch config, `configs/models/<name>.yaml` (nine adapters are presets of `adapter: diffusers`, see above). A widely used checkpoint that needs other settings than its adapter's default has a config of its own: `flux_1_dev` runs FLUX.1-dev with the `flux` adapter, as the `model_name` (or `adapter`) in the file says. Mode: T2I = text-to-image, Edit = image editing, T2I & Edit = single adapter handles both via `request.conditioning_images`. Each `configs/models/<name>.yaml` header lists every variant, default knobs, and any setup quirks (gated repo, external clone, multi-GPU sharding). The configs are demos of one shape: the first eight prompts of DrawBench (ImgEdit for the edit-only models) scored with PickScore, one image per prompt, the default seed, and images regenerated on a rerun; a config that departs from one of these settings says why in its header.

A `dummy` adapter is also registered for smoke tests and CI (not counted or listed below): it needs no weights or GPU and returns a solid color per prompt (edits blend the source image with that color). Use `model_name: dummy`, `model_path: none` to check a benchmark end to end on CPU.

| Config | Mode | Paper | Code | Model |
|---|---|---|---|---|
| `auraflow` | T2I | [![Blog](https://img.shields.io/badge/Blog-fal.ai-blue)](https://blog.fal.ai/auraflow) | | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/fal/AuraFlow-v0.3) |
| `bagel` | T2I & Edit | [![arXiv](https://img.shields.io/badge/arXiv-2505.14683-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.14683) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/ByteDance-Seed/Bagel) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT) |
| `blip3o` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2505.09568-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.09568) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/JiuhaiChen/BLIP3o) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/BLIP3o/BLIP3o-Model-4B) |
| `blip3o_next` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2510.15857-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.15857) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/JiuhaiChen/BLIP3o) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/BLIP3o/BLIP3o-NEXT-SFT-3B) |
| `cogview` | T2I | | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/zai-org/CogView4) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/zai-org/CogView4-6B) |
| `deepgen` | T2I & Edit | [![arXiv](https://img.shields.io/badge/arXiv-2602.12205-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2602.12205) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/DeepGenTeam/DeepGen) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/deepgenteam/DeepGen-1.0-diffusers) |
| `emu3` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2409.18869-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2409.18869) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/baaivision/Emu3) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/BAAI/Emu3-Gen-hf) |
| `emu35` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2510.26583-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.26583) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/baaivision/Emu3.5) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/BAAI/Emu3.5-Image) |
| `ernie_image` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2605.25347-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.25347) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/baidu/ernie-image) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Baidu/ERNIE-Image) |
| `firered_image_edit` | Edit | [![arXiv](https://img.shields.io/badge/arXiv-2602.13344-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2602.13344) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/FireRedTeam/FireRed-Image-Edit) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.1) |
| `flux` | T2I & Edit | [![Blog](https://img.shields.io/badge/Blog-bfl.ai-blue)](https://bfl.ai/blog/flux-2) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/black-forest-labs/flux) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) |
| `flux_1_dev` | T2I & Edit | [![Blog](https://img.shields.io/badge/Blog-bfl.ai-blue)](https://bfl.ai/blog/24-08-01-bfl) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/black-forest-labs/flux) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/black-forest-labs/FLUX.1-dev) |
| `flux_1_schnell` | T2I & Edit | [![Blog](https://img.shields.io/badge/Blog-bfl.ai-blue)](https://bfl.ai/blog/24-08-01-bfl) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/black-forest-labs/flux) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/black-forest-labs/FLUX.1-schnell) |
| `flux_2_dev` | T2I & Edit | [![Blog](https://img.shields.io/badge/Blog-bfl.ai-blue)](https://bfl.ai/blog/flux-2) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/black-forest-labs/flux2) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/black-forest-labs/FLUX.2-dev) |
| `flux_2_klein_9b` | T2I & Edit | [![Blog](https://img.shields.io/badge/Blog-bfl.ai-blue)](https://bfl.ai/blog/flux-2) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/black-forest-labs/flux2) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) |
| `flux_2_klein_base_4b` | T2I & Edit | [![Blog](https://img.shields.io/badge/Blog-bfl.ai-blue)](https://bfl.ai/blog/flux-2) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/black-forest-labs/flux2) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) |
| `flux_2_klein_base_9b` | T2I & Edit | [![Blog](https://img.shields.io/badge/Blog-bfl.ai-blue)](https://bfl.ai/blog/flux-2) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/black-forest-labs/flux2) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) |
| `flux_3_image_klein` | T2I | [![Blog](https://img.shields.io/badge/Blog-bfl.ai-blue)](https://bfl.ai/blog/flux-3) | | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/black-forest-labs/flux-3-image-klein) |
| `glm_image` | T2I | [![Blog](https://img.shields.io/badge/Blog-z.ai-blue)](https://z.ai/blog/glm-image) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/zai-org/GLM-Image) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/zai-org/GLM-Image) |
| `hidream` | T2I & Edit | [![arXiv](https://img.shields.io/badge/arXiv-2505.22705-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.22705) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/HiDream-ai/HiDream-I1) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/HiDream-ai/HiDream-I1-Full) |
| `hunyuan` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2405.08748-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2405.08748) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/Tencent/HunyuanDiT) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Tencent-Hunyuan/HunyuanDiT-Diffusers) |
| `hunyuan_image_2_1` | T2I | [![Blog](https://img.shields.io/badge/Blog-hunyuan.tencent.com-blue)](https://hunyuan.tencent.com/image/en) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/Tencent-Hunyuan/HunyuanImage-2.1) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/hunyuanvideo-community/HunyuanImage-2.1-Diffusers) |
| `infinity` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2412.04431-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2412.04431) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/FoundationVision/Infinity) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/FoundationVision/infinity) |
| `instruct_pix2pix` | Edit | [![arXiv](https://img.shields.io/badge/arXiv-2211.09800-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2211.09800) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/timothybrooks/instruct-pix2pix) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/timbrooks/instruct-pix2pix) |
| `janus_pro` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2501.17811-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2501.17811) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/deepseek-ai/Janus) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/deepseek-ai/Janus-Pro-7B) |
| `joyai_image` | T2I & Edit | [![arXiv](https://img.shields.io/badge/arXiv-2605.04128-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.04128) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/jd-opensource/JoyAI-Image) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Diffusers) |
| `kolors` | T2I | [![Tech Report](https://img.shields.io/badge/Tech_Report-PDF-blue)](https://github.com/Kwai-Kolors/Kolors/blob/master/imgs/Kolors_paper.pdf) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/Kwai-Kolors/Kolors) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Kwai-Kolors/Kolors-diffusers) |
| `krea` | T2I | [![Blog](https://img.shields.io/badge/Blog-krea.ai-blue)](https://www.krea.ai/krea-2-open-source) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/krea-ai/krea-2) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/krea/Krea-2-Turbo) |
| `llada` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2604.20796-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2604.20796) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/inclusionAI/LLaDA2.0-Uni) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/inclusionAI/LLaDA2.0-Uni) |
| `longcat_image` | T2I & Edit | [![arXiv](https://img.shields.io/badge/arXiv-2512.07584-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2512.07584) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/meituan-longcat/LongCat-Image) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/meituan-longcat/LongCat-Image) |
| `lumina_2` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2503.21758-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.21758) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/Alpha-VLLM/Lumina-Image-2.0) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0) |
| `ming_lite` | T2I & Edit | [![arXiv](https://img.shields.io/badge/arXiv-2505.02471-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.02471) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/inclusionAI/Ming) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/inclusionAI/Ming-Lite-Uni) |
| `minimax_h3_image` | T2I | | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/MiniMax-AI/MiniMax-H3-Image) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) |
| `nano_banana` | T2I | [![Docs](https://img.shields.io/badge/Docs-ai.google.dev-blue)](https://ai.google.dev/gemini-api/docs/image-generation) | | [![API](https://img.shields.io/badge/API-Model-4285F4)](https://ai.google.dev/gemini-api/docs/models/gemini-2.5-flash-image) |
| `nano_banana_2` | T2I | [![Docs](https://img.shields.io/badge/Docs-ai.google.dev-blue)](https://ai.google.dev/gemini-api/docs/image-generation) | | [![API](https://img.shields.io/badge/API-Model-4285F4)](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-image) |
| `omnigen` | T2I & Edit | [![arXiv](https://img.shields.io/badge/arXiv-2409.11340-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2409.11340) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/VectorSpaceLab/OmniGen) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Shitao/OmniGen-v1-diffusers) |
| `pixart` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2403.04692-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2403.04692) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/PixArt-alpha/PixArt-sigma) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS) |
| `qwen_image` | T2I & Edit | [![arXiv](https://img.shields.io/badge/arXiv-2508.02324-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2508.02324) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/QwenLM/Qwen-Image) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Qwen/Qwen-Image-2512) |
| `qwen_image_2_1` | T2I & Edit | [![Blog](https://img.shields.io/badge/Blog-qwen.ai-blue)](https://qwen.ai/blog?id=qwen-image-2.1) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/QwenLM/Qwen-Image-2.1) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Qwen/Qwen-Image-2.1) |
| `qwen_image_v1` | T2I & Edit | [![arXiv](https://img.shields.io/badge/arXiv-2508.02324-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2508.02324) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/QwenLM/Qwen-Image) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Qwen/Qwen-Image) |
| `sana` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2501.18427-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2501.18427) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/NVlabs/Sana) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers) |
| `sana_sprint` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2503.09641-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.09641) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/NVlabs/Sana) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers) |
| `sdxl` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2307.01952-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2307.01952) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/Stability-AI/generative-models) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |
| `show_o2` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2506.15564-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.15564) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/showlab/Show-o) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/showlab/show-o2-7B) |
| `stable_diffusion` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2403.03206-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2403.03206) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/Stability-AI/sd3) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) |
| `stable_diffusion_3_5_large` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2403.03206-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2403.03206) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/Stability-AI/sd3.5) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) |
| `step1x_edit` | Edit | [![arXiv](https://img.shields.io/badge/arXiv-2504.17761-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.17761) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/stepfun-ai/Step1X-Edit) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/stepfun-ai/Step1X-Edit) |
| `z_image` | T2I & Edit | [![arXiv](https://img.shields.io/badge/arXiv-2511.22699-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2511.22699) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/Tongyi-MAI/Z-Image) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Tongyi-MAI/Z-Image) |
| `z_image_turbo` | T2I & Edit | [![arXiv](https://img.shields.io/badge/arXiv-2511.22699-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2511.22699) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/Tongyi-MAI/Z-Image) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) |
