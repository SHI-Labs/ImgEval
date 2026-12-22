<h1 align="center">🎨 ImgEval</h1>

<p align="center">
  <b>A unified framework for evaluating text-to-image and image-editing models.</b><br/>
  Run any model on any benchmark — one config, one command, one comparable score.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
  <a href="pyproject.toml"><img alt="Python" src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white"></a>
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white">
  <a href="docs/models.md"><img alt="Models" src="https://img.shields.io/badge/Models-49-FFD21E?logo=huggingface&logoColor=000"></a>
  <a href="docs/benchmarks.md"><img alt="Benchmarks" src="https://img.shields.io/badge/Benchmarks-17-4C9AFF"></a>
  <a href="docs/reward-models.md"><img alt="Reward Backends" src="https://img.shields.io/badge/Reward_Backends-9-7B61FF"></a>
  <a href="https://doi.org/10.5281/zenodo.25370018"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25370018.svg"></a>
</p>

---

## What is ImgEval?

Evaluating image models is fragmented: every model ships its own inference code, every benchmark its own prompts and scoring logic. Benchmarking one model means gluing two unrelated repos together — and doing it across many models and benchmarks means juggling a dozen incompatible codebases.

**ImgEval makes them interchangeable.** Models, benchmarks, and scorers are all plugins behind a common interface, so any **model × benchmark × evaluator** combination just works. You write one launch config naming the three, and a single command runs the model — text-to-image *or* image editing — and scores its outputs into a comparable `overall_score`. It ships with **49 models, 17 benchmarks, and 9 reward backends** (see [Built-ins](#-built-ins)), all mixable, and adding your own is a drop-in file.

```
                    img_eval config.yaml
                            │
   ┌────────────────────────┼────────────────────────┐
   ▼                        ▼                         ▼
 model                  benchmark                evaluator
 (FLUX, Qwen-Image,     (GenEval, WISE,          (reward model
  Step1X-Edit, …)        ImgEdit, GEdit, …)       or MLLM judge)
   │                        │                         │
   └──── generate / edit ───┴──────── score ─────────┘
                            │
                            ▼
              outputs/runs/.../summary.json   →   overall_score
```

Any column swaps independently — point the same benchmark at a different model, or the same model at a different benchmark, just by editing the config.

## ✨ Features

| | |
|---|---|
| 🔀  **Mix and match** | Any model × any benchmark × any scorer — they're interchangeable plugins, no glue code |
| ⚡  **One launch command** | `img_eval <config.yaml>` runs the model and scores its outputs end-to-end |
| 📐  **Standard benchmarks** | Built-in T2I / editing benchmarks that score as their official evaluation code does (prompts, judge questions, score formulas), checked against it by tests |
| 🏆  **Two ways to score** | `reward_model` (CLIPScore, PickScore, HPSv3, …) or `mllm_as_judge` (local vLLM / remote VLM API) |
| 🖼️  **T2I + image editing** | One adapter handles both, branching on `request.conditioning_images` |
| 🚀  **Multi-GPU** | Generation and reward evaluation both shard across GPUs via Accelerate |
| 🧪  **Reproducible** | Strict typed configs (Pydantic v2), seeded generation, and run bundles that record the settings, seeds and versions behind every score |

## 📊 Built-ins

<table>
  <tr>
    <td align="center"><b><a href="docs/models.md">🤖 49 Models</a></b><br/><sub>SD3.5 · FLUX · SANA · PixArt-Σ · CogView4 · Qwen-Image · BAGEL · Janus-Pro · OmniGen · Step1X-Edit · Lumina · Show-o2 · …</sub></td>
    <td align="center"><b><a href="docs/benchmarks.md">📐 17 Benchmarks</a></b><br/><sub>GenEval · GenEval2 · T2I-CompBench · T2I-CoReBench · WISE · DrawBench · DPG-Bench · TIIF-Bench · GEdit · ImgEdit · RISEBench · …</sub></td>
    <td align="center"><b><a href="docs/reward-models.md">🏆 9 Reward Backends</a></b><br/><sub>CLIPScore · PickScore · ImageReward · HPSv3 · DreamSim · ProbScore · UnifiedReward · SciScore · GenEval Detector</sub></td>
  </tr>
</table>

## 📦 Installation

```bash
git clone https://github.com/SHI-Labs/ImgEval.git && cd ImgEval
python -m pip install -e . -c constraints-gpu-py312.txt   # Python 3.12, the tested versions
```

The install bundles everything to run **all built-in models on all built-in benchmarks**, including the local vLLM-based MLLM judge. `constraints-gpu-py312.txt` pins every dependency to the version ImgEval is tested with (torch 2.11, vLLM 0.26, transformers 5.19, diffusers 0.43), for Python 3.12 on Linux x86_64. Use Python 3.12: the prebuilt flash-attn wheel needed by `bagel`, `infinity`, `llada`, `step1x_edit` and `hidream` (O1-Image variants) is cp312-only, and it is built for CUDA 12: these adapters also need the CUDA 12 runtime library (`libcudart.so.12`) on the machine.

A plain `python -m pip install -e .` installs the latest versions the requirements allow, **not the tested stack**: a new release of a dependency can break an adapter or change the images it generates. It is the install for Python 3.11, which the constraints file does not cover (everything but the flash-attn adapters installs and runs).

<details>
<summary><b>CUDA wheel mismatch?</b></summary>

vLLM pins the torch version (2.11), and the default PyPI wheels of torch and vLLM are CUDA 13 builds, which need an NVIDIA driver ≥ 580 (`nvidia-smi` shows `CUDA Version: 13.x`). On an older CUDA 12.x driver `torch.cuda.is_available()` returns `False`; install the CUDA 12.9 builds of the same versions first. The constraints file pins the CUDA 13 packages, so this route ends with the plain install:

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install https://github.com/vllm-project/vllm/releases/download/v0.26.0/vllm-0.26.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
python -m pip install -e .
```
</details>

<details>
<summary><b>Heavy reward backends (optional extras)</b></summary>

Most reward backends (`clipscore`, `pickscore`, `probscore`, `unifiedreward`, `dreamsim`, `sciscore`, `geneval_detector`) work out of the box. Two need extra installs:

```bash
python -m pip install -e ".[reward-hpsv3]"        # +deepspeed + opencv-python (~300 MB)
python -m pip install -e ".[reward-imagereward]"  # ImageReward's runtime deps (fairscale, CLIP), then:
python -m pip install image-reward==1.5 --no-deps
```

A launch file that names a backend whose package is missing is rejected when it is loaded, before anything is generated, and the message gives the install command.

`image-reward` pins `timm==0.6.13` and transformers 4.27, which conflict with img_eval's, so it goes in without its
pins; img_eval patches it to run on transformers 5 / timm 1.x (scores match the original stack).

</details>

<details>
<summary><b>Adapter setup quirks</b></summary>

A few adapters need extras. Each `configs/models/<adapter>.yaml` header documents what's required (external GitHub clones for vendored repos like `bagel` / `step1x_edit` / `infinity` / `llada` / `blip3o` / `ming_lite` / `show_o2` / `emu35`, and CPU offload for models that don't fit on a single 80 GB GPU).
</details>

## ⚡ Quick start

A launch config has three sections — the **model** to run, **how** to run it, and **what to evaluate on**:

```yaml
generation:                              # ← the model
  model_name: flux
  model_path: black-forest-labs/FLUX.2-klein-4B
  width: 1024
  height: 1024
  num_inference_steps: 4                 # a step-distilled checkpoint: 4 steps, no guidance
  guidance_scale: 1.0
  batch_size: 2

general:                                 # ← runtime
  num_gpu: 1
  output_dir: outputs

evaluation:                              # ← the benchmark + scorer
  benchmark: geneval
  evaluator_config:
    reward_model_config: { backend: geneval_detector, config_path: reward.yaml }
  dataset_limit: -1                      # full benchmark; the configs in configs/models/ set 8 for a fast demo
```

Save it as `my_run.yaml`, in any directory, and run it ([all options](docs/config.md)):

```bash
img_eval my_run.yaml
```

ImgEval generates the images, scores them, and writes a run bundle:

```
outputs/runs/flux/flux.2-klein-4b/geneval/
├── gen/                     # generated images, and generation_manifest.json (the settings they were made with)
├── eval_geneval_detector/   # one directory per reward backend (eval/ for an MLLM judge)
│   ├── summary.json         # ← the comparable score
│   ├── results.jsonl        # per-document scores
│   └── run_manifest.json    # the settings, seeds and versions used
├── model.json
└── run.log
```

```jsonc
// summary.json
{
  "benchmark": "geneval",
  "overall_score": 0.78,
  "num_evaluated": 553,
  "coverage": 1.0,           // share of the documents to be scored that got a score
  "tag_scores": {
    "single_object": { "overall_score": 1.00 },
    "two_object":    { "overall_score": 0.91 },
    "counting":      { "overall_score": 0.72 },
    "colors":        { "overall_score": 0.89 }
    // … position, color_attr
  }
}
```

Every file in `configs/models/` except `template.yaml` is a ready-to-run launch config as well; each scores a few
DrawBench (or ImgEdit) prompts with PickScore as a quick demo:

```bash
img_eval configs/models/sana.yaml
```

Running many judge-scored benchmarks? Keep one judge server running instead of starting one per run: see
[`docs/judges.md`](docs/judges.md).

## 🧩 Extend

Models, benchmarks, and reward backends are auto-discovered — add one by dropping in a file, no central registry to touch.

| Add a... | Copy this template | Read this guide |
|---|---|---|
| **Model adapter** | [`examples/model.py`](examples/model.py) | [`docs/models.md`](docs/models.md) |
| **Benchmark** | [`examples/benchmark.py`](examples/benchmark.py) + [`benchmark.yaml`](examples/benchmark.yaml) | [`docs/benchmarks.md`](docs/benchmarks.md) |
| **Reward backend** | [`examples/reward.py`](examples/reward.py) | [`docs/reward-models.md`](docs/reward-models.md) |

External benchmarks: point `IMG_EVAL_BENCHMARK_PATHS=/your/path` at any directory with the same `<name>/benchmark.yaml + utils.py` layout, and check one on CPU in seconds with `img_eval check-benchmark path/to/benchmark_dir`. External adapters: reference them out-of-tree with `generation.adapter: my_pkg.my_module:MyModel`.

## 🤝 Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how to add a model, benchmark or reward backend, run the tests, and propose dependency changes. Found a bug, or want a model or benchmark supported? [Open an issue](https://github.com/SHI-Labs/ImgEval/issues). Release notes live in [`CHANGELOG.md`](CHANGELOG.md).

## 🙏 Acknowledgements

ImgEval's plugin architecture is inspired by [`lmms-eval`](https://github.com/EvolvingLMMs-Lab/lmms-eval). We also thank the authors of the upstream models, benchmarks, and reward models integrated in this framework; full attributions and licenses are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

This work was supported in part by Google Cloud credits from a Gemini Academic Program Award.

## 📚 Citation

If you use ImgEval in your research or benchmark evaluations, please cite this repository using the BibTeX below or via GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{li2026imgeval,
  title     = {ImgEval: A Unified Framework for Evaluating Text-to-Image and Image-Editing Models},
  author    = {Jialuo Li and Humphrey Shi},
  year      = {2026},
  month     = {December},
  publisher = {Zenodo},
  version   = {v0.1.0},
  doi       = {10.5281/zenodo.25370018},
  url       = {https://doi.org/10.5281/zenodo.25370018}
}
```

## 📄 License

Apache-2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The license covers ImgEval's own code. Benchmark prompts, datasets and model weights keep their own licenses, and some are restricted: GenEval2's upstream is CC BY-NC 4.0 (non-commercial), and several benchmarks state no license. [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) lists every source with its license.
