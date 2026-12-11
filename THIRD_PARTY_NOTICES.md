# Third-party notices

ImgEval's own code is licensed under the Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). This file
lists what comes from other projects: the official evaluation code that the built-in benchmarks reproduce, and code
adapted from other repositories, each with its source, the license its authors chose and their copyright notice.

Benchmark datasets and model weights are not part of this repository or of the `img-eval` package. ImgEval downloads
them at run time, and each keeps its own license: the Data column below and the headers of `configs/models/*.yaml`
say where they come from. Model repositories that an adapter asks you to clone (`repo_path`) are not distributed
either.

"No license" means that the upstream repository has no license file and its README states none (checked on
2026-11-24). The terms of that material are unknown; ask its authors before reusing it for more than running the
benchmark.

## Benchmarks

Each benchmark in `src/img_eval/benchmarks/<name>/` reproduces the scoring of the benchmark's official evaluation
code. The column "Reproduced in ImgEval" says what was taken from that code: judge prompts copied word for word,
and reply-parsing rules and score formulas written again for ImgEval's hooks.

| Benchmark | Official code, as cited in `utils.py` | Code license | Reproduced in ImgEval | Data |
|---|---|---|---|---|
| `arenat2ihard` | [banyuanhao/Arena-T2I-Hard](https://github.com/banyuanhao/Arena-T2I-Hard) @ `aa16a27`: `score_benchmark.py`, `faithfulness/gemini_faithfulness.py` | MIT | Judge system prompt (verbatim); answer parsing, dependency gating, score formula | [`lmarena-ai/Arena-T2I-Hard`](https://huggingface.co/datasets/lmarena-ai/Arena-T2I-Hard) @ `1e5f734`, the official dataset (MIT), loaded directly |
| `commonsenset2i` | [zeyofu/Commonsense-T2I](https://github.com/zeyofu/Commonsense-T2I) @ `07f2fdb`: `evaluate.py` | Apache-2.0 | Judge question (verbatim); tie-break and pair scoring | `shi-labs/CommonsenseT2I` @ `49f1662`: copy of [`CommonsenseT2I/CommonsensenT2I`](https://huggingface.co/datasets/CommonsenseT2I/CommonsensenT2I) (Apache-2.0) |
| `dpgbench` | [TencentQQGYLab/ELLA](https://github.com/TencentQQGYLab/ELLA) @ `3c228f1`: `dpg_bench/compute_dpg_bench.py` | Apache-2.0 | Question dependency rule and score formulas | `shi-labs/DPG-Bench` @ `f7f1626`: `dpg_bench/dpg_bench.csv` and `dpg_bench/prompts/` of the same commit (Apache-2.0) |
| `drawbench` | none (a prompt list, scored by a reward model) | n/a | Nothing | `shi-labs/DrawBench` @ `82e2655`: the 200 DrawBench prompts published with [Imagen](https://arxiv.org/abs/2205.11487); no license |
| `gedit` | [stepfun-ai/Step1X-Edit](https://github.com/stepfun-ai/Step1X-Edit) @ `4cca05d`: `GEdit-Bench/`, whose prompts are those of [TIGER-AI-Lab/VIEScore](https://github.com/TIGER-AI-Lab/VIEScore) (`viescore/vie_prompts.py`) | Apache-2.0 (Step1X-Edit), MIT (VIEScore) | VIEScore SC and PQ prompts (verbatim); reply parsing, retry rule, score formulas and averages | `shi-labs/GEdit` @ `bcda423`: copy of [`stepfun-ai/GEdit-Bench`](https://huggingface.co/datasets/stepfun-ai/GEdit-Bench) (MIT) |
| `geneval` | [djghosh13/geneval](https://github.com/djghosh13/geneval) (no commit cited): `evaluation/evaluate_images.py`, `evaluation/summary_scores.py` | MIT | Include/exclude rubric, color prompts, thresholds, position rule and task mean, written again with another detector in `evaluators/rewards/geneval_detector.py` | `shi-labs/GenEval` @ `3f4bac2`: `prompts/evaluation_metadata.jsonl` of the same repository (MIT) |
| `geneval2` | [facebookresearch/GenEval2](https://github.com/facebookresearch/GenEval2) @ `a6e82d2`: `evaluation.py` | CC BY-NC 4.0 | Soft-TIFA scoring: accepted answers, question suffix, per-prompt geometric mean | `shi-labs/GenEval2` @ `f54cd91`: `geneval2_data.jsonl` of the same commit (CC BY-NC 4.0) |
| `imgedit` | [PKU-YuanGroup/ImgEdit](https://github.com/PKU-YuanGroup/ImgEdit) @ `b798481`: `Benchmark/Basic/`, `Benchmark/UGE/` | No license | Score parsing, rounding and type averages; the judge prompts come with the data | `shi-labs/ImgEdit` @ `b20e02f`: `Benchmark/` of the same commit (no license) with the images of `Benchmark.tar` in [`sysuyy/ImgEdit`](https://huggingface.co/datasets/sysuyy/ImgEdit) (Apache-2.0) |
| `longbencht2i` | [yczhou001/LongBench-T2I](https://github.com/yczhou001/LongBench-T2I) @ `332c11e`: `evaluate.py`, `utils/evaluator.py`, `utils/prompt.py` | MIT | Evaluator prompt (verbatim); score regex and means | `shi-labs/LongBench-T2I` @ `e9b035a`: `data/instruction.jsonl` of the same commit (MIT) |
| `lpdbench` | [basiclab/PromptMoG](https://github.com/basiclab/PromptMoG) @ `80e7c78`: `eval_utils/eval_lpd.py`, `gen_utils/dataset.py` | Apache-2.0 according to the README badge; no license file | Question suffix; "Yes"-probability scoring and means; prompt lower-casing | `shi-labs/LPD-Bench` @ `3d00c74`: `data/lpd_bench/` of the same commit |
| `risebench` | [PhoenixZ810/RISEBench](https://github.com/PhoenixZ810/RISEBench) @ `aac4c6f` (completion rule @ `ce8cba3`), now [VisionXLab/RISEBench](https://github.com/VisionXLab/RISEBench): `RISEBench/gpt_eval.py` | No license | Score-extraction patterns (verbatim); dimension weights, completion rule and result table; the judge prompts come with the data | `shi-labs/RISEBench` @ `1614934`: `datav2_total_w_subtask.json` and `data.zip` of [`VisionXLab/RISEBench`](https://huggingface.co/datasets/VisionXLab/RISEBench) with the judge prompts of `gpt_eval.py` filled in; no license |
| `sciencet2i` | [Jialuo-Li/Science-T2I](https://github.com/Jialuo-Li/Science-T2I) @ `385fb71`: `eval/eval_t2i_with_lmm.py` | Apache-2.0 | Judge prompts (verbatim); score parsing and mean | [`Jialuo21/Science-T2I`](https://huggingface.co/datasets/Jialuo21/Science-T2I) @ `2b3fe13`, the official dataset (Apache-2.0) |
| `spatialgeneval` | [AMAP-ML/SpatialGenEval](https://github.com/AMAP-ML/SpatialGenEval) @ `8b294b5`: `scripts/spatialgeneval_stage1_eval.py`, `scripts/spatialgeneval_stage2_acc.py` | No license | Judge prompt (verbatim); reply validation, vote rule and accuracy | `shi-labs/SpatialGenEval` @ `cdae653`: `eval/SpatialGenEval_T2I_Prompts.jsonl` of the same commit; no license |
| `t2icompbench` | [Karine-Huang/T2I-CompBench](https://github.com/Karine-Huang/T2I-CompBench) @ `4aa4042`: `MLLM_eval/gpt4v_eval.py` | MIT | Category prompts (adapted: upstream's scoring criteria, with the instruction around them reworded); score parsing and averages | `shi-labs/T2I_CompBench` @ `28c787c`: the validation prompts of the same repository (MIT), with noun phrases precomputed |
| `t2icorebench` | [KlingTeam/T2I-CoReBench](https://github.com/KlingTeam/T2I-CoReBench) @ `ebf7b7a`, now [KlingAIResearch/T2I-CoReBench](https://github.com/KlingAIResearch/T2I-CoReBench): `evaluate.py` | Apache-2.0 | Judge system prompt (verbatim); yes/no parsing, retry rule and per-dimension means | `shi-labs/T2I-CoReBench` @ `d55d23d`: `data/*.json` of the same commit (Apache-2.0) |
| `tiifbench` | [A113N-W3I/TIIF-Bench](https://github.com/A113N-W3I/TIIF-Bench) @ `cca586f`: `eval/eval_with_vlm.py`, `eval/summary_results.py`, `eval/summary_dimension_results.py` | No license | Judge prompts (verbatim); yes/no parsing, rounding and group scores | `shi-labs/TIIF-Bench` @ `7307133`: `data/` of the same commit; no license |
| `wise` | [PKU-YuanGroup/WISE](https://github.com/PKU-YuanGroup/WISE) @ `09b5539`: `WISE_legacy/gpt_eval.py`, `WISE_legacy/Calculate.py` | No license | Judge prompts (verbatim); score parsing, retries, WiScore weights and category aggregation | `shi-labs/WISE` @ `de11cbe`: `WISE_legacy/data/*.json` of the same commit; no license |

The `shi-labs/*` datasets are copies made for ImgEval so that a benchmark loads one table with a fixed schema; their
dataset cards describe the conversion. Every benchmark pins its dataset to the revision given above (the full commit
hash is `dataset.kwargs.revision` in its `benchmark.yaml`). GenEval2 is released by its authors for non-commercial use only (CC BY-NC
4.0), which applies to its data and to the evaluation script that `geneval2` follows.

## Code and prompts adapted from other projects

| In ImgEval | Adapted from | License |
|---|---|---|
| `src/img_eval/models/janus_pro.py`: `_generate_one` | [deepseek-ai/Janus](https://github.com/deepseek-ai/Janus) `generation_inference.py` (the prompt formatting and `generate`) | MIT |
| `src/img_eval/models/bagel.py`: model construction in `BagelModel.__init__`, `_build_runtime_device_map` | [ByteDance-Seed/Bagel](https://github.com/ByteDance-Seed/Bagel) `app.py` | Apache-2.0 |
| `src/img_eval/models/emu35.py`: prompt templates, aspect-ratio table, `_filter_logits`, `_Emu35ImageLogitsProcessor` | [baaivision/Emu3.5](https://github.com/baaivision/Emu3.5) `configs/example_config_t2i.py`, `src/utils/logits_processor.py` | Apache-2.0 |
| `src/img_eval/models/emu35.py`: `_forward` in `_patch_emu3_qk_norm` | [huggingface/transformers](https://github.com/huggingface/transformers) 5.19.0 `src/transformers/models/emu3/modeling_emu3.py` (`Emu3Attention.forward`) | Apache-2.0 |
| `src/img_eval/models/emu3.py`: `Emu3Model.generate`, default prompt suffix and negative prompt | huggingface/transformers 5.19.0 `docs/source/en/model_doc/emu3.md` (image generation example) | Apache-2.0 |
| `src/img_eval/models/show_o2.py`: sampler set-up in `__init__`, `ShowO2Model.generate` | [showlab/Show-o](https://github.com/showlab/Show-o) `show-o2/inference_t2i.py` | Apache-2.0 |
| `src/img_eval/models/blip3o.py`: `smart_tokenizer_and_embedding_resize` | [JiuhaiChen/BLIP3o](https://github.com/JiuhaiChen/BLIP3o) (branch `main`) `blip3o/train/train.py`, a shortened form of the function of that name in [tatsu-lab/stanford_alpaca](https://github.com/tatsu-lab/stanford_alpaca) `train.py` | Apache-2.0 (stanford_alpaca); BLIP3o has no license |
| `src/img_eval/models/blip3o.py`: pipeline call and prompt format | JiuhaiChen/BLIP3o (branch `main`) `inference.py` | No license |
| `src/img_eval/models/_transformers5_compat.py`: the default RoPE functions in `_install_rope_default_init` and `patch_vendored_rope_class` | huggingface/transformers 4.57.1 `src/transformers/modeling_rope_utils.py` (`_compute_default_rope_parameters`) | Apache-2.0 |
| `src/img_eval/evaluators/rewards/geneval_detector.py` | djghosh13/geneval `evaluation/evaluate_images.py` (see `geneval` above) | MIT |
| `src/img_eval/evaluators/rewards/unifiedreward.py`: system prompt | [CodeGoat24/UnifiedReward](https://github.com/CodeGoat24/UnifiedReward) `inference_qwen/image_generation/qwen_point_score_ACS_image_generation.py` | MIT |
| `src/img_eval/evaluators/rewards/probscore.py`: system prompt, pre-filled reply, request parameters and score arithmetic | [SHI-Labs/Imago](https://github.com/SHI-Labs/Imago) `src/imago/rewards/probscore.py` | Apache-2.0 |

ImgEval changed all of this code: it is rewritten for ImgEval's adapter and reward-model interfaces.

## Copyright notices and license texts

### MIT License

- Arena-T2I-Hard: Copyright (c) 2026 The Arena-T2I-Hard authors
- VIEScore: Copyright (c) 2024 Max W.F. Ku
- GenEval: Copyright (c) 2023 Dhruba Ghosh
- LongBench-T2I: Copyright (c) 2025 Yucheng Zhou
- T2I-CompBench: Copyright (c) 2023 HKU
- Janus: Copyright (c) 2023-2024 DeepSeek.
- UnifiedReward: Copyright (c) 2025 Yibin Wang (王逸彬)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### Apache License 2.0

The license text is in [`LICENSE`](LICENSE). Copyright notices of the sources that carry one:

- Science-T2I: Copyright (c) 2025 Vision-X-NYU
- Emu3.5: Copyright 2025 BAAI. and/or its affiliates.
- Transformers: Copyright 2024 The HuggingFace Team. All rights reserved. (`modeling_emu3.py`: Copyright 2024
  HuggingFace Inc. team. All rights reserved.)
- Show-o: Copyright 2025 NUS Show Lab.
- stanford_alpaca: Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
- Imago: Copyright 2026 The Imago Authors (`probscore.py`: Copyright 2026 Jayce-Ping)

BAGEL, Commonsense-T2I, ELLA, Step1X-Edit and T2I-CoReBench ship the Apache-2.0 text without a copyright line; none
of these repositories has a `NOTICE` file. Imago has one. What it says about the file used here: "This product
includes software developed by the Flow-Factory project (https://github.com/X-GenGroup/Flow-Factory), Copyright 2026
Jayce-Ping, licensed under the Apache License, Version 2.0."; files that originate from Flow-Factory keep their
copyright headers, as `probscore.py` does.

### Creative Commons Attribution-NonCommercial 4.0 International

- GenEval2: Copyright (c) 2024 Meta Platforms, Inc. and affiliates. License:
  <https://creativecommons.org/licenses/by-nc/4.0/>. Changes: ImgEval asks the questions through an OpenAI-compatible
  API and scores the judge's top-20 token probabilities instead of the full softmax; the data copy holds the rows of
  `geneval2_data.jsonl` unchanged.

### No license

RISEBench, SpatialGenEval, TIIF-Bench and WISE (evaluation code and benchmark data), the evaluation code of ImgEdit
(its dataset repository is tagged Apache-2.0), the DrawBench prompt list, and the `main` branch of BLIP3o are
published without a license. PromptMoG (LPD-Bench) states Apache-2.0 in a README badge only. ImgEval credits these
sources above; their authors keep all rights they have not granted.
