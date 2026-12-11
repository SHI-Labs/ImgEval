# Adding a Reward Backend

## Overview

Reward backends live in `src/img_eval/evaluators/rewards/`, one file each, named after the backend: a run imports
`img_eval.evaluators.rewards.<backend>` only when a launch config asks for that backend, so a missing dependency of
one backend never affects the others. Each backend:

1. Subclasses `BaseRewardModel`
2. Registers with `@register_reward_model("name", supported_inference_backends=(...))`
3. Implements `from_config` (classmethod) + either `score()` (accelerate) or `build_backend_request()` + `parse_backend_response()` (openai)

Copy `examples/reward.py` as a starting point.

## Two inference backends

| Backend | Use case | Required methods | How it works |
|---------|----------|------------------|--------------|
| `accelerate` | Local GPU scoring (CLIPScore, PickScore, ImageReward, HPSv3, GenEval-style detectors) | `score(prompts, images)` | Framework calls `score()` directly in-process |
| `openai` | Chat-based VLM scoring (ProbScore, UnifiedReward) | `build_backend_request()` + `parse_backend_response()` | Framework routes through OpenAI-compatible API (local vLLM or remote) |

## Accelerate backend (minimal)

`src/img_eval/evaluators/rewards/my_reward.py`:

```python
"""My custom reward model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model
from PIL import Image

if TYPE_CHECKING:
    from img_eval.config import RewardConfig
    from img_eval.evaluators.backends.base import BaseBackend


@register_reward_model("my_reward", supported_inference_backends=("accelerate",))
class MyRewardModel(BaseRewardModel):
    def __init__(
        self,
        device: str = "auto",
        dtype: str = "float32",
        batch_size: int = 8,
        model_name: str = "org/my-scoring-model",
    ) -> None:
        self.device = self._resolve_device(device)
        self.dtype = str(dtype).strip()
        self.batch_size = max(1, int(batch_size))
        # self.model = YourModel.from_pretrained(model_name).to(self.device).eval()

    @classmethod
    def from_config(cls, cfg: RewardConfig, backend: BaseBackend) -> MyRewardModel:
        kwargs = cfg.backend_kwargs
        return cls(
            device=str(kwargs.get("device", cfg.device)),
            dtype=str(kwargs.get("dtype", cfg.dtype)),
            batch_size=int(kwargs.get("batch_size", cfg.batch_size)),
            model_name=str(kwargs.get("model_name", "org/my-scoring-model")),
        )

    def score(self, prompts: list[str], images: list[Image.Image]) -> list[float]:
        scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(prompts), self.batch_size):
                batch_prompts = prompts[start:start + self.batch_size]
                batch_images = [img.convert("RGB") for img in images[start:start + self.batch_size]]
                # ... compute per-pair scores ...
                scores.extend([0.5] * len(batch_prompts))  # placeholder
        return scores
```

Register a profile in `configs/eval/reward.yaml`:

```yaml
my_reward:
  inference_backend: accelerate
  backend_kwargs:
    device: auto                      # cuda when available, else cpu
    dtype: float32
    batch_size: 8                     # images per forward pass in score()
```

Reference from a launch config:

```yaml
evaluation:
  benchmark: drawbench
  evaluator_config:
    reward_model_config:
      backend: my_reward
      config_path: reward.yaml
```

## OpenAI backend (chat-based VLM)

For models that score by asking a VLM via OpenAI-compatible chat:

```python
@register_reward_model("my_vlm_reward", supported_inference_backends=("openai",))
class MyVLMRewardModel(BaseRewardModel):
    def __init__(self, temperature: float = 0.6, max_new_tokens: int = 2048) -> None:
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    @classmethod
    def from_config(cls, cfg, backend):
        kw = cfg.backend_kwargs
        return cls(
            temperature=float(kw.get("temperature", 0.6)),
            max_new_tokens=int(kw.get("max_new_tokens", 2048)),
        )

    def build_backend_request(self, request_id: str, prompt: str, image: Image.Image) -> BackendRequest:
        return BackendRequest(
            request_id=request_id,
            operation="chat_completion",
            payload={
                "messages": [
                    {"role": "system", "content": 'Score 1-10. Respond ONLY {"score": <n>}.'},
                    {"role": "user", "content": [
                        {"type": "image_pil", "image": image},
                        {"type": "text", "text": f'Prompt: "{prompt}"'},
                    ]},
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_new_tokens,
            },
        )

    def parse_backend_response(self, response: BackendResponse) -> float:
        text = (response.text or "").strip()
        m = re.search(r'"score"\s*:\s*(\d+(?:\.\d+)?)', text)
        if m is None:
            raise ValueError(f"no score in the reply: {text[:200]!r}")  # a failed sample, not a 0
        return float(m.group(1))
```

OpenAI backends also need a vLLM/API config file at `configs/eval/<backend_id>/local.yaml` (or `remote.yaml`):

```yaml
backend: local                    # "local" = start vLLM; "remote" = use existing API endpoint
api:
  model: org/my-vlm-model
  batch_size: 32                  # requests in flight at once (concurrency), not a batch
vllm:
  serve_config:                   # vllm serve settings (backend: local)
    model: org/my-vlm-model       # required; the model the server loads
    tensor-parallel-size: 1
    max-model-len: 8192
    gpu-memory-utilization: 0.8
image_jpeg_quality: 90            # images sent as JPEG at this quality (default); null: as lossless PNG
```

And the `reward.yaml` profile points at it:

```yaml
my_vlm_reward:
  inference_backend: openai
  config_path: my_vlm_reward/local.yaml
  backend_kwargs:
    temperature: 0.6
    max_new_tokens: 2048
```

A reply that `parse_backend_response` rejects with `ValueError` (a UnifiedReward reply cut off at `max_new_tokens`
before its scores) is asked for again up to `parse_retry_max_rounds` times (profile key, default 0; 2 in the shipped
`unifiedreward` profile). A request that still fails after `api.max_retries`, or a reply still
rejected, or a score that is NaN or infinite (any backend), is a failed sample: it is left out of the averages and
counted in `num_samples_failed`, in `summary.json` and in the document's row of `results.jsonl` (whose
`overall_score` is `null` when none of its samples was scored). If every request fails, the benchmark fails. So raise
`ValueError` for an unreadable reply instead of returning 0, which would count as a real score.

## API reference

### BaseRewardModel

```python
class BaseRewardModel(abc.ABC):
    _DTYPE_MAP: ClassVar[dict[str, torch.dtype]]           # "float32" / "float16" / "bfloat16"
    groups_by_prompt: ClassVar[bool] = False                # True if score() compares images of one prompt
    required_packages: ClassVar[tuple[str, ...]] = ()       # import names of packages an install can lack
    install_command: ClassVar[str] = ""                     # how to install them
    @staticmethod
    def _resolve_device(device: str) -> str: ...           # "auto" → cuda-if-available else cpu

    @classmethod
    @abc.abstractmethod
    def from_config(cls, cfg: RewardConfig, backend: BaseBackend) -> BaseRewardModel: ...

    # accelerate
    def score(self, prompts: list[str], images: list[Image.Image]) -> list[float]: ...

    # openai
    def build_backend_request(self, request_id: str, prompt: str, image: Image.Image) -> BackendRequest: ...
    def parse_backend_response(self, response: BackendResponse) -> float: ...
    def infer_backend_batch(self, backend, requests, progress=None) -> list[BackendResponse]: ...   # optional

    def close(self) -> None: ...   # optional
```

`infer_backend_batch` sends the requests of one batch; by default it is `backend.infer_batch(requests)`. Override it
when a score takes more than one request per image, the second depending on the reply to the first (`probscore`
does): send each round through `backend.infer_batch`, which keeps the configured concurrency and retries, and return
one response per image for `parse_backend_response`.

Set `groups_by_prompt = True` when a score depends on the other images of the same prompt (DreamSim's diversity
score does). Multi-GPU evaluation then keeps every prompt's images on one rank and in one `score()` call; by default
requests are split per image.
Such a model needs at least two images per prompt: a run that would give it one (`images_per_prompt: 1`, or
`eval_random_sample: true`, which keeps one random image per prompt) fails when its config is loaded.

Name in `required_packages` the packages your backend needs that an install of img_eval can lack (an extra, a package
installed apart), by the names they are imported under, and give the command that installs them in `install_command`.
A launch file that names the backend in an environment without one of them is then refused when it is loaded, with
that command, instead of failing after every image is generated. The packages are looked up, not imported.

### `@register_reward_model`

```python
@register_reward_model(
    "backend_id",
    supported_inference_backends=("accelerate",),    # or ("openai",) or ("accelerate", "openai")
)
```

### RewardConfig (passed to `from_config`)

| Field | Type | Notes |
|---|---|---|
| `backend` | `str` | Backend id, e.g. `"my_reward"` |
| `inference_backend` | `str` | `"accelerate"` or `"openai"` |
| `device` | `str` | Default `"auto"` (CUDA when available, else CPU; resolve it with `_resolve_device`). A `device` in `backend_kwargs` takes precedence. |
| `dtype` | `str` | Default `"float32"`. A `dtype` in `backend_kwargs` takes precedence. |
| `batch_size` | `int` | Default `8`. Requests each process hands to the model per call when an accelerate backend runs on several GPUs; also the fallback when `backend_kwargs` sets no `batch_size` ([Batch sizes](#batch-sizes)) |
| `backend_kwargs` | `dict[str, Any]` | The profile's `backend_kwargs` mapping: the model's own settings, which take precedence over the fields above. Its keys are parameters of the backend's `__init__` (checked when the launch file is loaded) |
| `openai` | `RewardOpenAIConfig \| None` | Populated for openai backends |

### BackendRequest / BackendResponse

```python
@dataclass(frozen=True)
class BackendRequest:
    request_id: str
    operation: Literal["chat_completion", "reward_score"]
    payload: dict[str, Any]

@dataclass(frozen=True)
class BackendResponse:
    request_id: str
    operation: Literal["chat_completion", "reward_score"]
    text: str | None = None       # chat response
    score: float | None = None    # direct score (accelerate path)
    raw: Any | None = None
    logprobs: Any | None = None   # token logprobs, for a score computed from token probabilities
    error: str | None = None
```

## Config layout

```
configs/eval/
  reward.yaml                     # all backend profiles
  judge_*.yaml                    # MLLM judge configs (see judges.md)
  probscore/{local,remote}.yaml
  unifiedreward/{local,remote}.yaml
  my_vlm_reward/local.yaml        # your custom openai backend's vLLM config
```

`reward.yaml` profile shape:

```yaml
my_reward:
  inference_backend: accelerate       # or "openai"
  # config_path: my_reward/local.yaml # required for openai backends
  backend_kwargs:
    device: auto
    dtype: float32
    batch_size: 8                     # images per forward pass in score()
    # the backend's other options: every key here must be a parameter of its __init__
```

### Batch sizes

Three settings are called `batch_size`. Only the first one sets how many images a reward model scores at once:

| Setting | Where | Meaning |
|---|---|---|
| `backend_kwargs.batch_size` | a profile in `reward.yaml` | Images per forward pass in `score()`; this one sets speed and GPU memory |
| `batch_size` at the top of a profile (`RewardConfig.batch_size`, default 8) | a profile in `reward.yaml` | With an accelerate backend on several GPUs (`num_gpu > 1`): requests each process hands to the model per call. Also the fallback when `backend_kwargs` sets no `batch_size` |
| `api.batch_size` | an OpenAI backend's `<backend>/local.yaml` or `remote.yaml`, and the judge configs | Requests in flight at once (concurrency) |

To make PickScore score faster, raise `backend_kwargs.batch_size` in its profile. A top-level `batch_size` changes nothing on one GPU, because the value in `backend_kwargs` takes precedence. The same holds for `device` and `dtype`.

`backend_kwargs` may hold only options its backend takes. Any other key, a misspelt one for instance, stops the run
when the launch file is loaded, before an image is generated; the error names the key, the backend and the keys the
backend takes. Of the built-in backends, `imagereward` and `geneval_detector` score one image per call and have no
`batch_size`; `clipscore`, `hpsv3` and `dreamsim` have no `dtype`; `dummy` takes no key at all.

## Conventions

- **`from_config` precedence**: prefer `backend_kwargs[X]` over `cfg.X` (top-level fields are defaults; profile overrides win).
- **Options are the constructor's parameters**: the keys a profile may put in `backend_kwargs` are the parameters of your `__init__`, and `from_config` reads each of them from `cfg.backend_kwargs` under that name. A key that is not a parameter is rejected when the launch file is loaded. A constructor that takes `**kwargs` accepts any key.
- **Batch in `score()`** — chunk by `self.batch_size` under `torch.no_grad()`; return exactly `len(prompts)` floats.
- **Optional deps**: import heavy / optional packages inside `__init__`, not at the top of the module, and declare them in `required_packages` / `install_command`: the module is imported when a launch file names the backend, to read what the backend declares.
- **Transformers shims**: if a model depends on transformers internals that shift across versions, patch in-module — see `imagereward.py` / `hpsv3.py`.

## Reference backends

- `src/img_eval/evaluators/rewards/clipscore.py` — accelerate, open_clip cosine similarity
- `src/img_eval/evaluators/rewards/probscore.py` — openai, a score from token log-probabilities, two requests per image
- `src/img_eval/evaluators/rewards/unifiedreward.py` — openai, multi-dimensional scoring
- `src/img_eval/evaluators/rewards/dreamsim.py` — accelerate, per-prompt pairwise diversity (non-trivial aggregation in `score()`)
- `src/img_eval/evaluators/rewards/geneval_detector.py` — accelerate, HF Mask2Former + open_clip with structured metadata lookup

## Built-in backends

These backends ship under `src/img_eval/evaluators/rewards/`. Profile defaults live in `configs/eval/reward.yaml`; OpenAI-backed backends keep their vLLM/API config under `configs/eval/<backend>/local.yaml`.

A `dummy` backend (profile `dummy` in `configs/eval/reward.yaml`) is also registered for smoke tests and CI (not counted or listed below): it scores each image by its mean pixel intensity, loads no model and runs on CPU. It is not a quality metric.

`dreamsim` scores the diversity among the images of each prompt, not each image: run it with
`generation.images_per_prompt` of 2 or more and `evaluation.eval_random_sample: false` (the shipped model configs set
`true`).

`geneval_detector` checks each image against the rubric GenEval gives its prompt (objects, counts, colors,
positions), so it scores GenEval's prompts only (`benchmark: geneval`). A prompt without a rubric stops the evaluation
with an error that names the prompt; it is not scored 0.

`imagereward` and `hpsv3` need an extra install (see the README's installation section), and `dreamsim` a package of
the base install. A launch file that names one of them where its package is missing stops when it is loaded, with the
command that installs it.

Weights are downloaded on first use. Most backends keep them in the Hugging Face cache (`HF_HOME`); two use their own
directory under your home:

| Backend | Weights go to | Move them with |
|---|---|---|
| `imagereward` | `~/.cache/ImageReward` | `download_root` in the profile (or in its `backend_kwargs`) |
| `dreamsim` | `~/.cache/dreamsim` (checkpoints and the DINO code it loads through `torch.hub`) | `backend_kwargs.cache_dir` |

A backend served by a local vLLM server (`backend: local` in its `<backend>/local.yaml`) starts that server as a local
judge does ([judges.md](judges.md#local-judge-server-port-and-address)): on `127.0.0.1`, without usage statistics.

| Backend | Mode | Paper | Code | Model |
|---|---|---|---|---|
| `clipscore` | accelerate | [![arXiv](https://img.shields.io/badge/arXiv-2104.08718-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2104.08718) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/jmhessel/clipscore) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/openai/clip-vit-large-patch14) |
| `dreamsim` | accelerate | [![arXiv](https://img.shields.io/badge/arXiv-2306.09344-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2306.09344) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/ssundaram21/dreamsim) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/neggles/dreamsim) |
| `geneval_detector` | accelerate | [![arXiv](https://img.shields.io/badge/arXiv-2310.11513-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2310.11513) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/djghosh13/geneval) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/facebook/mask2former-swin-small-coco-instance) |
| `hpsv3` | accelerate | [![arXiv](https://img.shields.io/badge/arXiv-2508.03789-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2508.03789) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/MizzenAI/HPSv3) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/MizzenAI/HPSv3) |
| `imagereward` | accelerate | [![arXiv](https://img.shields.io/badge/arXiv-2304.05977-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2304.05977) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/THUDM/ImageReward) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/THUDM/ImageReward) |
| `pickscore` | accelerate | [![arXiv](https://img.shields.io/badge/arXiv-2305.01569-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2305.01569) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/yuvalkirstain/PickScore) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/yuvalkirstain/PickScore_v1) |
| `probscore` | openai api | [![arXiv](https://img.shields.io/badge/arXiv-2612.16496-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.16496) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/SHI-Labs/Imago) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Qwen/Qwen3.5-9B) |
| `sciscore` | accelerate | [![arXiv](https://img.shields.io/badge/arXiv-2504.13129-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.13129) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/Jialuo-Li/Science-T2I) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/Jialuo21/SciScore) |
| `unifiedreward` | openai api | [![arXiv](https://img.shields.io/badge/arXiv-2503.05236-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.05236) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/CodeGoat24/UnifiedReward) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Model-FFD21E)](https://huggingface.co/CodeGoat24/UnifiedReward-2.0-qwen3vl-8b) |

`pickscore` reports the official PickScore of its model card (logit scale × cosine similarity of the CLIP-H text and
image embeddings), typically between 17 and 24; it is not rescaled to 0–1.

`clipscore` reports the cosine similarity between the CLIP ViT-L/14 embeddings of the image and of the prompt, a
number between -1 and 1. It is the raw cosine: the CLIPScore of the paper linked above is 2.5 × max(cosine, 0).

### ProbScore

`probscore` is the rating of prompt-image alignment, from 1 to 10, that a vision-language model is expected to give
under its own token probabilities, divided by 10: a number from 0.1 to 1. It comes from Imago
([SHI-Labs/Imago](https://github.com/SHI-Labs/Imago), `src/imago/rewards/probscore.py`). For the same image, prompt
and server, ImgEval sends the requests of that implementation and computes the same value.

The model is asked to rate the alignment from 1 to 10 and to answer in JSON, and its reply is pre-filled up to the
score, so that the next token is the rating's first digit. One request reads the top-20 log-probabilities of that
token, which gives `p(d)` for the digits 1 to 9. The tokenizer writes "10" as "1" + "0", so a second request, sent
only when `p("1")` is at least 1e-4, pre-fills the reply up to that "1" and splits `p("1")` between a 10 (the next
token is "0") and a 1 (the next token ends the number). The score is `E[s] / 10` with
`E[s] = sum(s * p(s)) / sum(p(s))` over `s = 1..10`.

The default model is [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), served by vLLM. The score depends on the
model served: another model gives other numbers, so name the model when you report a ProbScore. Images are uploaded
as JPEG at quality 85 (`backend_kwargs.jpeg_quality` in the profile), as in Imago's implementation; the server
config's `image_jpeg_quality` does not apply to this backend.

Scores repeat exactly only for requests sent one at a time to one running server. With concurrent requests, and after
the server is restarted, a single image's score moves by about a thousandth as a rule and by a few hundredths now
and then; the mean over a benchmark moves by less than one thousandth.

```yaml
evaluation:
  benchmark: drawbench
  evaluator_config:
    reward_model_config:
      backend: probscore
      config_path: reward.yaml
```

- **Local server** (`config_path: probscore/local.yaml`, the `probscore` profile's default): ImgEval starts vLLM with
  Qwen3.5-9B on one GPU for the run and stops it afterwards.
- **Your own server** (`config_path: probscore/remote.yaml` in the profile): start the server, and set `base_url` and
  `model` in `remote.yaml` if they differ.

  ```bash
  vllm serve Qwen/Qwen3.5-9B --host 127.0.0.1 --port 8080 --gpu-memory-utilization 0.85 \
    --max-model-len 32768 --max-num-seqs 512 --enable-prefix-caching --reasoning-parser qwen3
  ```

  These are the settings of `local.yaml` and of Imago's `scripts/serve_probscore.sh`, which also exports
  `VLLM_USE_FLASHINFER_SAMPLER=0` (it turns off vLLM's FlashInfer top-p/top-k sampler; ProbScore's requests are
  greedy and do not use it). The server must return token log-probabilities (`logprobs`, `top_logprobs`) and
  continue a pre-filled assistant message (`continue_final_message`), as vLLM does.

A reply that cannot be scored (the continuation is not a space and a digit, no digit from 1 to 9 is among the top-20
candidates, or the server returns no log-probabilities) is a failed sample: it is left out of the averages and counted
in `num_samples_failed`, as for every reward backend. This is the one difference from Imago's implementation, which
gives such a reply the score 0.1.
