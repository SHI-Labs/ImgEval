# Changelog

## 0.1.0

First public release. ImgEval runs text-to-image and image-editing models on standard benchmarks with one command,
`img_eval <config.yaml>`, and scores the images with an MLLM judge or a reward model.

### Models
- 49 built-in models, each with a ready-to-run launch config in `configs/models/`: 27 text-to-image, 3 image-editing
  and 19 that do both, from SDXL, SD3.5, FLUX, SANA and Qwen-Image to unified models such as BAGEL, Janus-Pro and
  Show-o2 ([docs/models.md](docs/models.md)).
- `adapter: diffusers` runs any diffusers pipeline from YAML alone (nine built-in models are presets of it),
  `adapter: modular_diffusers` runs models that diffusers ships as a `ModularPipeline`, and
  `adapter: openai_compatible` generates and edits through an OpenAI-compatible images API. `gemini` generates with
  Google's Gemini image models through the Gemini API.

### Benchmarks
- 17 built-in benchmarks ([docs/benchmarks.md](docs/benchmarks.md)): 14 text-to-image and 3 image-editing (GEdit,
  ImgEdit, RISEBench). 15 are scored by an MLLM judge; DrawBench and GenEval by reward models (GenEval by
  `geneval_detector`, a port of its detector-based evaluation to a Hugging Face Mask2Former checkpoint, whose scores
  can differ from the official detector's). ImgEdit's multi-turn documents are generated turn by turn and not scored: the
  official benchmark judges them by hand.
- Scoring follows each benchmark's official evaluation code where it has one: the questions the judge is asked, how
  replies are parsed, score formulas, aggregation, the headline number, and when the judge is asked again. Where the
  official code has a defect, img_eval does what it intends (DPG-Bench, T2I-CompBench, RISEBench, and ImgEdit's
  UGE prompt, whose response format lacks the score line, and parser, which misses a score followed by a remark),
  and GEdit and RISEBench judge images at their own size
  where the official scripts resize them first; [docs/benchmarks.md](docs/benchmarks.md#differences-from-the-official-scripts)
  describes each difference. Arena-T2I-Hard
  uses the official code's individual check mode (one judge call per question). LPD-Bench scores the probability of
  "Yes" as the judge's first reply token, from its top logprobs. You choose the judge model, and each benchmark's
  decoding settings (`benchmark_args`) can be overridden in the launch file.
- Datasets are mirrored under the `shi-labs` organization on the Hugging Face Hub, except Arena-T2I-Hard's official
  `lmarena-ai/Arena-T2I-Hard` and Science-T2I's official `Jialuo21/Science-T2I`; every benchmark pins its dataset to a revision.

### Evaluation
- MLLM judge (`mllm_as_judge`, [docs/judges.md](docs/judges.md)): a local vLLM server started for the run
  (`judge_local.yaml`, Qwen2.5-VL-7B-Instruct; `judge_local_qwen3vl8b.yaml` with GenEval2's official judge), one
  server kept running across runs (`judge_shared.yaml`), or OpenAI-compatible endpoints with load balancing
  (`judge_remote.yaml`).
- Judge benchmarks let a reply run to 32,768 tokens (GenEval2 and LPD-Bench: 1), enough for a judge that thinks before it answers;
  `max_tokens: -1` sets no limit.
- Images go to the judge (and to UnifiedReward over the API) as JPEG quality 90, about 8x smaller
  than a 1024x1024 PNG, so requests to a remote API upload fast. `image_jpeg_quality` in the judge config sets the
  quality; `null` sends each image file as it is, as the official evaluation scripts do. ProbScore uploads JPEG
  quality 85, which is part of its definition.
- Unusable judge replies and failed requests are counted in `summary.json`; a benchmark asks the judge again where its
  official script does.
- 9 reward backends ([docs/reward-models.md](docs/reward-models.md)): CLIPScore, PickScore, ImageReward, HPSv3,
  DreamSim, SciScore and the GenEval detector run locally; ProbScore and UnifiedReward ask a vision-language model
  over an OpenAI-compatible API (local vLLM or remote). ProbScore is the expected 1-10 alignment rating under
  Qwen3.5-9B's token probabilities, divided by 10, as defined in [Imago](https://github.com/SHI-Labs/Imago). Failed samples are left out and counted. PickScore is
  reported on its official scale (logit scale × cosine similarity, typically 17 to 24), not rescaled to 0–1.

### Running
- A launch file can list several benchmarks: the model loads once and the judge or reward model starts once, when
  the first benchmark has a request for it. A failed benchmark does not stop the others (`img_eval` then exits with
  status 1).
- Multi-GPU: `general.num_gpu` spreads generation, and local reward models, over several GPUs with Accelerate.
- Run bundles: `<output_dir>/runs/<model>/<model_path tail>/<benchmark>/` holds the images, `summary.json`,
  `results.jsonl`, `run_manifest.json` (the settings, seeds, versions and GPUs used) and `run.log`. Its results are
  of the images it holds: a run with other generation settings, or one that replaces images whose prompts changed,
  removes the earlier results before it writes an image; a run with the same settings and prompts keeps them (so a
  second evaluator can be added); and an evaluation that fails or is interrupted leaves no summary
  ([docs/config.md](docs/config.md#run-bundle)).
- Resume: with `overwrite_existing: false`, a rerun generates only the missing images, and again those that were
  generated with other settings or from other inputs, so an interrupted run resumes and another evaluator scores the
  same images. Images that record no settings (made with another tool, for example) are kept, scored and counted in
  the manifests. An API adapter's timeout, retry and concurrency settings can change between runs without a new
  request ([docs/config.md](docs/config.md#resuming)).
- Refused requests: a prompt that an API model's provider refuses (content policy, safety filter) yields no image
  and no placeholder, and the run goes on. `gen/refusals.jsonl` lists the refused images with the provider's reason,
  and evaluation leaves out the documents whose images are missing and counts them (`num_missing_images`). Every
  `summary.json` has `coverage`, the share of the documents to be scored that got a score, and the log line that ends an
  evaluation states it when it is below 100% ([docs/config.md](docs/config.md#coverage)). A rerun asks for the
  refused images again, unless `keep_refusals: true` takes the recorded refusals as final, so that the bundle can be
  scored again without a request to the provider. Requests that fail (rate limit, timeout, server error) are retried
  and then stop the run ([docs/config.md](docs/config.md#refused-requests)).
- Reproducible generation: sample k of every prompt gets the seed `generation.seed + k`, so a launch config writes
  the same images on every run with the same `batch_size`, `num_gpu`, GPU model and library versions; the manifests
  record all four.
- A mistake in the launch file is reported when the file is loaded, before anything runs: an error message and
  exit status 2. So are an option that a reward backend does not have, and a reward backend whose package is not
  installed (with the command that installs it).
- Ctrl-C and SIGTERM stop a run together with its multi-GPU workers and its judge's requests in flight; the exit
  status is 130 or 143.
- Errors name the failing benchmark and, for a hook, its file and the document; a dataset the Hub does not serve
  (rate limit, server error, gated or missing repository) fails with the Hub's answer as the root cause; images
  written entirely black are reported. Credentials are redacted from logs and manifests; a local judge server
  listens on 127.0.0.1 only and sends no usage statistics.

### Extending
- Add a model adapter, benchmark or reward backend by adding a file; plugins are discovered automatically. Templates
  are in `examples/`, guides in `docs/`, and the rules for pull requests in [CONTRIBUTING.md](CONTRIBUTING.md).
- External benchmarks via `IMG_EVAL_BENCHMARK_PATHS`, with Hub or local datasets (`.jsonl`, `.json`, `.csv`,
  `.parquet`, `save_to_disk` directories). Out-of-tree adapters via `adapter: my_pkg.my_module:MyModel`.
- `img_eval check-benchmark <dir or name>` runs a benchmark's hooks on CPU in seconds; `model_name: dummy` runs any
  launch config without a GPU.

### Installation
- `python -m pip install -e . -c constraints-gpu-py312.txt` installs everything the built-in models and benchmarks
  need, including the local vLLM judge, at the versions img_eval is tested with: `constraints-gpu-py312.txt` pins the
  GPU stack for Python 3.12 on Linux x86_64 (torch 2.11, vLLM 0.26, transformers 5.19, diffusers 0.43, flash-attn
  2.8.1).
- Without the constraints file, `python -m pip install -e .` installs the latest versions the requirements allow,
  which is not the tested stack. It is the install for Python 3.11. Extras: `reward-hpsv3`,
  `reward-imagereward`, `dev` and `full`.

### License
- img_eval's own code is Apache-2.0 (`LICENSE`, `NOTICE`). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the
  official evaluation code each benchmark reproduces and the code adapted in model adapters and reward backends, with
  their licenses and copyright notices.
- Benchmark prompts, datasets and model weights keep their own licenses. GenEval2 is CC BY-NC 4.0 (non-commercial);
  ImgEdit's evaluation code, RISEBench, SpatialGenEval, TIIF-Bench, WISE and the DrawBench prompts state none.

### Known issues
- vLLM 0.26.0 in the pinned GPU stack has 24 known vulnerabilities, fixed in 0.27.0-0.30.0. Most need access to the
  vLLM server, which the local judge binds to 127.0.0.1, so the exposure is other users of the same machine. One
  (CVE-2026-73558, an integer overflow in `act_and_mul_kernel`, fixed in 0.27.0) can give a request another request's
  output in the same batch, i.e. could mix up judge replies under heavy concurrency; whether img_eval's requests
  trigger it is not known. vLLM stays below 0.27 because 0.27+ requires torch 2.13, which the prebuilt flash-attn
  wheels do not support; the cap goes once one does. torch 2.11.0 has CVE-2025-3000 (`torch.jit.script` memory
  corruption, local), fixed in torch 2.13.
- The prebuilt flash-attn wheel exists only for Python 3.12 on Linux: `bagel`, `infinity`, `llada`, `step1x_edit`
  and the HiDream-O1-Image variants of `hidream` need it. `deepgen` and the OmniGen2 variants of `omnigen` run
  without it on another attention implementation: they log a WARNING that names it, and their images differ from
  those drawn with flash-attn.
- Generated images can differ across GPU models and library versions, and batched kernels can change their pixels
  slightly between batch sizes.
- GenEval2 scores are comparable with the GenEval 2 paper's only with its official judge
  (`judge_local_qwen3vl8b.yaml`), and neither GenEval2 nor LPD-Bench can use a thinking judge: they fail with one
  and say why.
