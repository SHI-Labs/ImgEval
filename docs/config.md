# Launch Config Reference

`img_eval <config.yaml>` runs one launch config. Every file in `configs/models/` is a ready-to-run example, and
`configs/models/template.yaml` lists every option. A launch config has three sections:

```yaml
generation:                  # the model; keys other than the run keys below go to the adapter's __init__
  model_name: sana           # registered adapter name (or a free name when `adapter` is set)
  model_path: Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers
  dtype: bfloat16            # adapter settings: width, height, num_inference_steps, guidance_scale, ...
  batch_size: 4

general:                     # optional
  num_gpu: 1
  output_dir: outputs

evaluation:
  benchmark: drawbench, geneval          # one name, a comma-separated list, or a YAML list
  evaluator_config:
    reward_model_config: {backend: pickscore, config_path: reward.yaml}
  dataset_limit: 8
```

Unknown top-level keys, and keys placed in the wrong section (e.g. `num_gpu` under `generation`), are rejected with
the key named. A launch file that cannot be read as one (invalid YAML, a key in the wrong section, a value of the
wrong kind) stops `img_eval` with an error message and exit status 2 before anything is downloaded or generated.

## `generation`

| Key | Default | Meaning |
|---|---|---|
| `model_name` | required | Adapter to run (see [models.md](models.md)) and the model's directory in the run bundle |
| `model_path` | required | Hub id or local path (a leading `~` is expanded), handed to the adapter |
| `adapter` | `model_name` | A registered adapter name (e.g. `diffusers`), or `my_pkg.my_module:MyModel` for an out-of-tree class. A name that no adapter registers is rejected when the launch file is loaded, with the list of names; an out-of-tree class is imported when the model is built |
| `batch_size` | `1` | Requests per `generate()` call, per process |
| `images_per_prompt` | `1` | Images generated per prompt |
| `seed` | `0` | Sample k of every prompt is generated with seed `seed + k`. A launch config writes the same images, bit for bit, when it runs again with the same `batch_size`, the same `num_gpu` and the same set of images to generate, on the same GPU model and library versions. The three decide which requests share a forward pass: `num_gpu` deals the requests to the processes, `batch_size` cuts each process's share into batches, and a resumed run batches only the images that are still missing. The diffusers adapters draw each image's starting noise from its own generator, so the batching does not change which image a sample gets, but GPU kernels round differently for other batch contents, which changes its pixels (visibly, for some models); GLM-Image samples a batch's tokens from its first seed. The other adapters draw from the global random state, seeded before each batch, so theirs repeat only for the same batches (always with `batch_size: 1`). For repeatable runs img_eval also turns off PyTorch's cuDNN attention, whose kernels over a KV cache can give different results on every call. The [run manifest](#run-manifests) records `batch_size`, `num_gpu`, the library versions and the GPU models the images were generated with |
| `overwrite_existing` | `true` | `false` keeps the images in `gen/` that were generated with this run's settings and inputs, and those that do not record their settings; it generates the missing ones and those generated with other settings or inputs ([below](#resuming)) |
| `keep_refusals` | `false` | With `overwrite_existing: false`, `true` takes the refusals an earlier run recorded as final: an image the provider refused for the same request and settings is not requested again ([below](#refused-requests)) |
| `output_format` | `png` | Image file format: `png`, `jpeg` or `webp`. Any other value is rejected when the launch file is loaded |
| anything else | | Passed to the adapter's `__init__` (`dtype`, `width`, `diffusers_kwargs`, ...) |

## `general`

| Key | Default | Meaning |
|---|---|---|
| `num_gpu` | `1` | `> 1` runs generation, and reward models with `inference_backend: accelerate`, on that many processes through Accelerate. The MLLM judge always runs in the main process. |
| `skip_evaluation` | `false` | Generate only; `evaluator_config` is then optional |
| `output_dir` | `outputs` | Root of the run bundles. A relative path is resolved against the directory `img_eval` is started in, once, when the launch file is loaded. |
| `dataset_dir` | Hugging Face cache | Where benchmark datasets are downloaded (a relative path is resolved like `output_dir`); see [Where files are written](#where-files-are-written) |

## `evaluation`

| Key | Default | Meaning |
|---|---|---|
| `benchmark` | required | One or more benchmarks ([benchmarks.md](benchmarks.md)). With several, the model loads once and the judge or reward model starts once for all of them: when the first benchmark has a request for it, so not at all if none has (documents that are generated and not scored). |
| `evaluator_config` | required unless `skip_evaluation` | Exactly one of `mllm_as_judge_config: {config_path}` ([judges.md](judges.md)) or `reward_model_config: {backend, config_path}` ([reward-models.md](reward-models.md)). A reward model can score every benchmark. A judge needs the benchmark's judge hooks: for one without them (`drawbench`, `geneval`) a judge config is rejected when the launch file is loaded. So is a remote judge or reward API without a key: every endpoint needs its `api_key` or `OPENAI_API_KEY` (`EMPTY` for a server without authentication); a server img_eval starts itself needs none |
| `dataset_limit` | `-1` | The first N docs the benchmark keeps, in dataset order. Docs whose generation plan is empty are skipped and do not count. `-1` runs them all; `0` is rejected when the launch file is loaded. A run whose `benchmark_args` select no document fails. Datasets are ordered by category, so a small limit changes what `overall_score` means ([benchmarks.md](benchmarks.md#partial-runs)). |
| `benchmark_args` | the benchmark's own | Overrides the `benchmark_args` in the benchmark's YAML key by key: the keys you set win, the others keep their defaults. A list is replaced, so `categories: [culture]` keeps only that category; where a built-in benchmark takes a list, a single name means the same (`categories: culture`), and an empty list or a name the benchmark does not have is an error that lists the valid names. With several benchmarks, each one receives these keys; built-in hooks ignore keys they do not use. |
| `eval_random_sample` | `false` | With `images_per_prompt > 1`, score one randomly chosen image per prompt (seeded by `IMG_EVAL_RANDOM_SEED`, default `0`). Must be `false` for `dreamsim`, which compares the images of each prompt |
| `log_judge_responses` | `false` | Write every judge reply to `eval/judge_responses.jsonl` |
| `overwrite_responses` | `true` | With `log_judge_responses`, `false` reuses logged replies to the very same requests (prompt, images, judge model and settings; logprobs included) and sends the others |

## Where values and files come from

- **One file**: the launch file is the only source of a run's settings; a key it leaves out takes the default in the
  tables above. Only `benchmark_args` has a second source, the benchmark's own YAML: the launch file's
  `benchmark_args` are merged over it key by key (nested mappings too; lists and other values are replaced). The
  `run_manifest.json` in each evaluation directory records the `benchmark_args` used.
- **Evaluator `config_path`**: an absolute path is used as it is. A relative one (`reward.yaml`,
  `judge_remote.yaml`) is looked up in two places, in this order:
  1. `<config root>/eval/`. For a launch file in `<root>/models/` or `<root>/runs/`, the config root is `<root>` if
     it has an `eval/` or `models/` directory; for any other launch file it is `configs/` in the current directory.
     A file of your own there takes precedence over the shipped one of the same name.
  2. `configs/eval/` of the ImgEval checkout the installed package runs from (the editable install of the README).
     So the shipped evaluator configs are found from any directory, wherever the launch file lies.

  A package installed as a wheel has no `configs/`: only the first place exists, so copy the evaluator configs you
  need. If the file is in neither place the error names both.
- **Benchmark files**: a benchmark's `dataset.path` (a local file or directory) and its `!function utils.<name>`
  references resolve against the benchmark's own directory; image paths its hooks return do too when the file exists
  there.

## Run bundle

```text
<output_dir>/runs/<model_name>/<model_path tail, lowercased>/<benchmark>/
  gen/                          generated images, generation_manifest.json, and refusals.jsonl if the
                                model's provider refused requests
  eval/                         MLLM judge: summary.json, results.jsonl, run_manifest.json
  eval_<backend>/               reward model (one directory per backend, so several can coexist)
  model.json                    the model_path whose images gen/ holds
  run.log
```

Only the last part of `model_path` names the directory, so `/ckpt/run_a/final` and `/ckpt/run_b/final` would share
one. A run whose `model_path` differs from the one in `model.json` stops before generating; give it another
`model_name` or `output_dir`.

The results in a bundle are of images made with the generation settings of the images it holds. Before a run
writes an image, it goes through the bundle's evaluation directories, the other evaluators' too, and removes the
results (`summary.json`, `results.jsonl`, `run_manifest.json`) that were made from images of other settings. Its log
then has a warning that names the directories:

```text
[GENERATION] Removed the results of earlier evaluations (eval_clipscore/): they scored images that were not made
with this run's generation settings (other settings or seed, or none recorded), so they do not describe the images
this run leaves in <gen directory>
```

What a result was made from is what its `run_manifest.json` recorded about the images (`generation`). It goes when
that names another fingerprint or seed than the run's, when it counts images without recorded settings
(`unrecorded_images`: nothing shows what such images were made with), or when there is no such record. Results of
the run's own settings stay, also when the run draws the images again (`overwrite_existing: true`): they remain a
record of images made with these settings, and their `run_manifest.json` names the sessions that drew the images
they scored. So a second evaluator is added by running the launch file again with it, whatever `overwrite_existing`
says; with `false` it scores the very same image files.

Results also go when the run replaces an image that was made from other inputs than the benchmark gives now: a
prompt or an input image in a custom benchmark's data was edited, or documents were inserted or removed so that the
later ones moved (an image is named after its document's position). Every evaluator scored the image that is
replaced, so the results of all of them go, with this warning:

```text
[GENERATION] Removed the results of earlier evaluations (eval/, eval_clipscore/): this run replaces 3 images that
were made from other inputs than the benchmark gives now (its dataset or generation plan changed since), so they do
not describe the images this run leaves in <gen directory>
```

Results stay when a run only adds images (documents appended to the data, a higher `dataset_limit` or
`images_per_prompt`) or generates none (documents removed at the end, lower values): every image they scored is
still in `gen/`, and their `summary.json` and `run_manifest.json` say how many documents and images per prompt they
cover.

An evaluation removes the previous results of its own directory when it starts. So a run with other settings that
dies while it generates leaves no results behind, and an evaluation that fails or is interrupted leaves no summary
(one that fails while it writes its results leaves `debug_failure.json`, which holds the error). A run that stops
before it generates, on a model that does not load for example, changes nothing. The judge's reply log,
`judge_responses.jsonl`, is not removed: `overwrite_responses` decides what becomes of it.

### Resuming

With `overwrite_existing: false`, re-running a launch config generates only the missing images: an interrupted run
resumes, and a run with another evaluator re-scores the same images. Each image img_eval writes records in its EXIF
ImageDescription a SHA-256 of its inputs (request type, prompt and input images), the fingerprint of the generation
settings, and its seed. Such an image is kept only if it was generated for this very request with this run's
settings. Otherwise it is generated again, and a warning gives the number of these images for each reason:

- **Other settings**: `model_path`, `adapter`, any adapter setting (resolution, steps, guidance, dtype, LoRA, ...),
  `seed` or `output_format` changed since the image was generated. So after a run with other settings died
  part-way, resuming it replaces the earlier configuration's images instead of scoring two configurations as one.
- **Other inputs**: the benchmark no longer gives the prompt or input images the image was generated from (its
  dataset or `doc_to_generation_plan` changed since).

An image that records no settings is never replaced by `overwrite_existing: false`: an image made with another tool
and put into `gen/` to be scored, for example. It is kept as it is and scored. Nothing shows what it was generated
with, so a warning at generation and one at evaluation give the number of such images, and the manifests count them
as `unrecorded_images` (below). If such an image records its inputs, those are still checked, and it is generated
again if they changed. To replace these images, set `overwrite_existing: true`.

The fingerprint covers what decides which image a request should produce, and nothing else. `batch_size` and
`num_gpu` are left out, so a run can be resumed with another batch size or on other GPUs (a resumed run batches
differently from the run it continues in any case); so are `overwrite_existing`, `keep_refusals`,
`images_per_prompt`, `dataset_limit` and the output directory. Credentials among the adapter settings are left out
too. The library versions, the GPU model and the contents of the weights are not settings and are not checked:
after upgrading img_eval or a library, or after replacing the files under a `model_path`, set
`overwrite_existing: true`.

The settings with which an API adapter carries its requests are left out as well: `timeout`, `max_retries`,
`retry_delay` and `max_concurrent_requests` of `openai_compatible` and `gemini`. They cannot change the image a
request returns, so a resumed run may change them and keeps its images, and the manifests do not list them.
`base_url` is covered: another endpoint can serve another model under the same name. A bundle of these two adapters
whose images were written while the four settings still counted records another fingerprint if its launch file sets
one of them; resuming it generates its images again, once.

### Refused requests

The provider of an API model can refuse a prompt (content policy, safety filter). img_eval then writes no image for
that request, and no placeholder either: a made-up image would be scored as if the model had drawn it. The run goes
on. At its end a warning gives the number of refused images, and `gen/refusals.jsonl` lists them, one per line, with
the provider's reason:

```json
{"image": "doc-000123-0", "reason": "NO_IMAGE", "inputs": "<sha-256>", "settings": "<sha-256>", "seed": 0}
```

`image` is the image's file name without its extension; `inputs`, `settings` and `seed` are what the image would
have recorded ([above](#resuming)), so the line says which request was refused. In a multi-turn benchmark, the
turns that would edit a refused turn's image are not requested and are listed as well. `generation_manifest.json`
counts the lines as `refused_images`. If an earlier run left an image for a request that is refused now, the image
is removed.

A refused image is a missing image, nothing more. Evaluation treats it like any other missing image ([below](#missing-images)).
Re-running the launch config with `overwrite_existing: false` asks for it again, and `refusals.jsonl` starts anew: it
describes the last session that generated. Only what the provider marks as refused is handled this way; a request
that fails (rate limit, timeout, server error) is retried and then stops the run
([models.md](models.md#refused-requests)).

`keep_refusals: true` takes the recorded refusals as final instead. A resumed run then asks for no image whose
refusal was recorded for the same request (prompt and input images) with the same settings and seed, the rule
that keeps an image. These lines stay in `refusals.jsonl` and the manifests go on counting them, so a bundle whose
other images exist is scored again, with another evaluator for example, without a request to the provider. A
refusal recorded for other settings or inputs, or one that records neither, is not kept: its image is requested.

### Missing images

A document is scored only if all its images exist: each of its `images_per_prompt` samples, and each turn of a
multi-turn document. A document with a missing image is left out of the scores. It does not count as zero, and every
built-in benchmark treats it this way. The scores then rest on fewer documents than the run has, and `summary.json`
says on how many ([Coverage](#coverage)). Evaluation warns when images are missing, and stops when no document has
its images.

### Coverage

`coverage` in `summary.json` is the share of the documents that were to be scored that got a score: documents
scored / (`num_expected_samples` - `num_not_judged`), a number from 0 to 1. It is computed the same way for every
benchmark, with a judge or a reward model, and a complete run has coverage 1.0.

- A document is scored when all its images exist, the benchmark's `process_results` returned for it, and its row in
  `results.jsonl` has an `overall_score` that is not `null`. A document is therefore not scored when one of its
  images is missing (a refused request, for example), when its hook raised (`num_process_results_failed`), or when
  the benchmark gave it no score: a judge reply that the benchmark leaves out, a document whose reward requests all
  failed. A judge reply that a benchmark's official rules count as a score of zero is a score.
- `num_expected_samples` is the number of documents of the run: those the `benchmark_args` select, cut to the first
  `dataset_limit`. Coverage is relative to the run, not to the full benchmark: a run with `dataset_limit: 8` that
  scores its 8 documents has coverage 1.0.
- `num_not_judged` is the number of those documents that the benchmark generates and, by design, does not judge:
  the multi-turn documents of ImgEdit ([benchmarks.md](benchmarks.md#differences-from-the-official-scripts)), the
  only built-in case. They were not to be scored, so they are outside coverage whether or not their images exist.
  The key is written when the number is not zero; a reward model scores every document, so it is never written
  with one. When no document of a run was to be scored, `coverage` is `null`.
- `num_missing_images` counts images, not documents: a document can miss several.
- `num_evaluated` is written by the benchmark's aggregation. For the built-in judge benchmarks it is the number of
  documents it aggregated: those with all their images whose `process_results` returned, whether or not a reply
  could be scored. So it is at least the number of documents scored. For a reward model it is the number of
  documents scored.

The line that ends a benchmark's evaluation in the log gives the coverage whenever it is below 100%:
`[EVALUATION] DONE evaluated=7 coverage=87.5% (7 of 8 documents scored)`.

### Run manifests

`gen/generation_manifest.json` is written by the generation phase. It holds the fingerprint and the settings it
covers, the `seed`, and one entry in `sessions` for each invocation that wrote images of these settings: its
`batch_size`, its `num_gpu`, how many of the images were pending, the versions of img_eval, torch, diffusers,
transformers and accelerate, and the GPU models. A bundle that one session wrote in full can be reproduced bit for
bit ([`seed`](#generation)); one that was resumed has several sessions. `unrecorded_images` is the number of the
bundle's images that were kept without recorded settings: no session wrote them, and nothing ties them to the
settings in the manifest (a bundle of images made elsewhere has only these, and no session). `refused_images` is
the number of images the provider refused in the last session, with the refusals it kept from earlier ones
([above](#refused-requests)). `complete` is `false`
while a session is writing and after one that was interrupted, when `gen/` can hold images of two configurations; an
evaluation stops if the manifest is not complete or names other settings than the run's.

`run_manifest.json`, in each evaluation directory, records what a score depends on. The generation settings in its
`model` section (`model_path`, `adapter`, the adapter settings as `adapter_kwargs`, `seed`, `output_format`,
`batch_size`, `num_gpu`)
and its `generation` entry, a copy of the generation manifest, are read from `gen/`, not from the launch file, so
they describe the images that were scored even if the launch file has been edited since, except those counted in
`generation.unrecorded_images`. `model.batch_size` and `model.num_gpu` are those of the last session (`null` when
no session wrote an image). `benchmark` holds the dataset (its path, split and the revision it is pinned to), the `benchmark_args`, the
evaluator's settings and
the evaluation seed; `paths` the run bundle's `gen/` and evaluation directories; `env` the same versions and GPU
models for the evaluating process, the number of processes that scored (`num_processes`, more than 1 only for a
reward model on several GPUs), and the vLLM version when a judge or reward model is served locally.

## Where files are written

`general.output_dir` holds the run bundles and nothing else. What a run downloads goes to caches outside it, each
with its own setting:

| What | Where | Moved by |
|---|---|---|
| Run bundles: images, scores, manifests, `run.log` | `outputs/` in the directory `img_eval` is started in | `general.output_dir` |
| Benchmark datasets | `general.dataset_dir`. Every file in `configs/models/` sets it to `~/.cache/huggingface/datasets`. Without the key: `$HF_DATASETS_CACHE`, else `$HF_HOME/datasets`, else `~/.cache/huggingface/datasets` | `general.dataset_dir`. `HF_HOME` moves the datasets only when the launch file does not set the key |
| Model weights loaded by Hub id: the generation model (`model_path`), reward models, the model of a local judge | The Hugging Face Hub cache, `~/.cache/huggingface/hub` | `HF_HOME` or `HF_HUB_CACHE`; or a local directory as `model_path` |
| Third-party model code of the adapters that need a clone (`repo_path`) | Where you cloned it; img_eval only reads it. The shipped configs expect `~/.cache/imgeval/repos/<name>` | `generation.repo_path` |
| DreamSim weights | `~/.cache/dreamsim` | `cache_dir` under the profile's `backend_kwargs` in `configs/eval/reward.yaml` |
| ImageReward weights | The ImageReward package's default, `~/.cache/ImageReward` | `download_root` in its profile |
| BAGEL's offload folder, used when the model does not fit on the GPUs: each run writes a directory of its own there and removes it when it ends; what a killed run leaves is removed by the next BAGEL run on the same machine | `~/.cache/img_eval/offload/bagel/` | No setting |
| Temporary files: the config and the log of a local judge server (`img_eval_vllm_*`), bookkeeping of a multi-GPU run | The system's temporary directory | `TMPDIR` |

## Command line

| Command | What it does |
|---|---|
| `img_eval <config.yaml>` | Generates and evaluates as the launch config says |
| `python -m img_eval.cli <config.yaml>` | The same, when the `img_eval` entry point is not on `PATH` |
| `img_eval check-benchmark <dir or name>` | Runs a benchmark's hooks on CPU ([benchmarks.md](benchmarks.md#check-it-on-cpu)) |
| `img_eval --version` | Prints the installed version |

`img_eval` exits with status 0 when every benchmark finished, 1 when one failed (the others still run), 2 for a
mistake in the launch file, 130 after Ctrl-C and 143 after SIGTERM. An interrupted or terminated run stops its
multi-GPU workers and the requests its judge has in flight before it exits, and says which it was, `Interrupted` or
`Terminated`: as the last line on the console and in the `run.log` of every benchmark it had not finished (one that
had neither failed nor completed its last step: its evaluation, or its generation with `skip_evaluation: true`).
A run stops within seconds, except when the signal arrives while the workers of a multi-GPU phase are starting up:
then it can take about 30 s, the time the Accelerate launcher gives a worker inside a `torch.distributed` call before
it kills it.

## Checking without a GPU

- `img_eval check-benchmark <benchmark dir or name>` runs a benchmark's hooks on CPU in seconds
  ([benchmarks.md](benchmarks.md#check-it-on-cpu)).
- `model_name: dummy` with `model_path: none` runs any launch config on CPU. The dummy model draws solid-colour
  images, and the `dummy` reward backend scores them.

## Environment variables

| Variable | Effect |
|---|---|
| `IMG_EVAL_BENCHMARK_PATHS` | Extra directories (`:`-separated) searched for `<name>/benchmark.yaml`. A built-in benchmark with the same name takes precedence. |
| `IMG_EVAL_RANDOM_SEED` | Seed for evaluation sampling (default `0`) |
| `IMG_EVAL_DIST_TIMEOUT_S` | Seconds a multi-GPU worker waits for the others (a slower worker, a dataset download) before the run fails (default `10800`; NCCL's own default is 600) |
| `IMG_EVAL_ALLOW_REMOTE_IMAGE_REFS=1` | Let reward requests fetch `http(s)://` image references |
| `IMG_EVAL_ALLOW_PUBLIC_VLLM_BIND=1` | Allow a local judge server to bind an address other than loopback (it has no authentication) |
| `CI=1` | Plain log lines instead of progress bars (also the default when stderr is not a terminal): a progress line every 100 items, and at least every 5 minutes while a stage advances |
