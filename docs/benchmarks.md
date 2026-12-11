# Adding a Benchmark

## Overview

Benchmarks are config-driven plugins. Each one is a directory with two files:

```
src/img_eval/benchmarks/<your_benchmark>/
  benchmark.yaml    # metadata + dataset + hook references
  utils.py          # the hook implementations
```

`utils.py` has no base classes or decorators — pure functions referenced from the YAML via `!function`. The framework auto-discovers benchmarks from the directory structure. Copy `examples/benchmark.py` + `examples/benchmark.yaml` as a starting point.

External benchmarks: point `IMG_EVAL_BENCHMARK_PATHS=/path/to/my/benchmarks` at any other directory with the same layout.

## Minimal benchmark (reward-only)

`benchmark.yaml`:

```yaml
benchmark: my_benchmark
task_type: t2i                   # "t2i" or "image_edit"; descriptive only (see "YAML reference")
reward_group_by:
  - category

dataset:
  path: your-org/your-dataset    # HF dataset id, or a local file/directory (see "Datasets" below)
  split: test
  # name: default                # HF config (optional)
  # preserve_media_columns:      # keep PIL images (edit benchmarks)
  #   - source_image

doc_to_generation_plan: !function utils.doc_to_generation_plan
```

`utils.py`:

```python
from __future__ import annotations

from typing import Any


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"prompt": str(doc["prompt"]).strip()}]
```

That's the whole benchmark — when paired with a reward backend (CLIPScore, PickScore, etc.), the framework does scoring and per-`reward_group_by` aggregation automatically via `src/img_eval/benchmarks/reward_utils.py`.

## Full benchmark (MLLM judge)

For VLM-judged scoring, define all four hooks. Minimal end-to-end example:

```python
from __future__ import annotations

from typing import Any


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def doc_to_generation_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"prompt": str(doc["prompt"]).strip()}]


def process_request(
    doc: dict[str, Any],
    image_paths: list[str],
    benchmark_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    args = benchmark_args or {}
    return {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_path", "image_path": image_paths[0]},
                {"type": "text", "text": f'Does this image match: "{doc["prompt"]}"? Answer yes or no.'},
            ],
        }],
        "temperature": float(args.get("temperature", 0.0)),
        "max_tokens": int(args.get("max_tokens", 32768)),  # room for a thinking judge; -1: no limit
    }


def process_results(
    doc: dict[str, Any],
    results: list[Any] | None = None,
) -> dict[str, Any]:
    raw = [str(r) for r in (results or [])]
    score = 1.0 if raw and "yes" in raw[0].lower() else 0.0
    return {
        "overall_score": score,
        "num_requests": len(raw),
        "num_parse_failed": 0,
        "category": doc["category"],
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r.get("overall_score") is not None]
    return {
        "overall_score": _mean([r["overall_score"] for r in scored]),
        "num_evaluated": len(results),
        "num_judge_requests": sum(r.get("num_requests", 0) for r in results),
        "num_judge_parse_failed": sum(r.get("num_parse_failed", 0) for r in results),
    }
```

For more complex patterns (multi-VQA, multi-turn editing, group-by-category aggregation), see `src/img_eval/benchmarks/geneval2/utils.py` (multi-VQA + atom_count grouping) and `src/img_eval/benchmarks/imgedit/utils.py` (multi-turn editing via `PreviousTurnOutput`).

## Check it on CPU

`img_eval check-benchmark` runs your hooks end to end in a few seconds, with no GPU, model weights or judge server:

```bash
img_eval check-benchmark path/to/my_benchmark                        # the directory holding benchmark.yaml
img_eval check-benchmark path/to/my_benchmark --reply '{"score": 4}' --limit 8
img_eval check-benchmark drawbench --reward                           # a registered name works too
```

The first `--limit` docs (default 4) go through a real run:
1. `doc_to_generation_plan` and the `dummy` model, which draws solid-colour images; edits blend the source image.
2. `process_request`, after which every judge request is converted as it would be for a real judge and answered with a canned reply (`--reply` sets it).
3. `process_results` and `aggregate_results`.

`--reward` scores with the `dummy` reward model instead, for benchmarks evaluated by a reward model. A benchmark without `process_request` (scored only by reward models, like `drawbench` and `geneval`) is always checked this way.

Datasets are cached where a run without `general.dataset_dir` caches them (`HF_DATASETS_CACHE`, else `HF_HOME/datasets`, else `~/.cache/huggingface/datasets`); `--dataset-dir` picks another directory.

The command prints:
- the number of images and requests;
- the first request, the first result row, and the summary.

The default reply is `<think>checked</think> 3`, which starts with reasoning as a thinking judge's does. A request that asks for `logprobs` is scored from the reply's tokens (`geneval2` and `lpdbench` score the first one), so by default it gets `Yes` instead, as the reply's only token; every built-in benchmark is checked without an option. Replies your parser rejects are counted in `num_judge_parse_failed`; when the evaluation fails, the command names the reply it gave. A failing hook exits with status 1 and names the hook, its `file:line`, the doc index and the doc's keys; `process_results` raising on any doc counts as a failure here, although a real run only leaves that doc out (see below).

The `benchmark:` name in your YAML must differ from the built-in names: a built-in benchmark of the same name takes precedence, and `check-benchmark` reports the clash.

## Hook signatures

The framework introspects your hook signatures and only passes the parameters you declare. All are flexible:

| Hook | Signature | Returns | When called |
|---|---|---|---|
| `doc_to_generation_plan` | `(doc, benchmark_args=None)` | `list[dict]` — one dict per turn, each `{"prompt": str, "images": [...]?}`; return `[]` to skip the doc | always |
| `process_request` | `(doc, image_paths, benchmark_args=None)` | `dict` or `list[dict]` — OpenAI-style chat payload(s) | mllm_as_judge only |
| `process_results` | `(doc, results=None, context=None)` | per-doc metrics dict; must include `"overall_score"` | mllm_as_judge only |
| `aggregate_results` | `(results, context=None)` | summary dict; must include `"overall_score"` | mllm_as_judge only |
| `doc_is_judged` | `(doc, benchmark_args=None)` | `bool` — `False` for a document that is generated and, by design, not judged | optional; mllm_as_judge only |

`context` (when present) carries: benchmark name, model name, counts, `num_expected_docs`, `num_evaluated_docs`, `num_missing_images`, `judge_used`. No built-in benchmark currently reads it — it's just an escape hatch.

`aggregate_results` returns the summary as a mapping; a bare number is taken as its `overall_score`. Any other return value (a forgotten `return`, a list) fails the benchmark with an error that names the hook: it is not turned into a score.

`doc_is_judged` is for a benchmark with documents that are generated and that no judge scores, by design (ImgEdit's multi-turn documents, which its authors judge by hand). A document for which it returns `False` gets no judge request, whatever `process_request` would return, and is outside `coverage`: `summary.json` counts these documents in `num_not_judged`. `process_results` is still called for it, with no replies, and writes its row. A reward model scores every document, so the hook has no effect with one. Without the hook every document is to be judged, and a document that `process_results` gives no score lowers the coverage.

`process_results` can also declare `benchmark_args`, `image_paths`, `image_paths_by_sample` (the images of each sample) and `num_attempts`: how many times each reply's request has been sent, in `results` order (above 1 after the parse-retry rounds, `judge_parse_retry_max_rounds` below), to stop asking again where the official script would.

### `doc_to_generation_plan` payload shapes

Per turn:
- `{"prompt": str}` — text-to-image
- `{"prompt": str, "images": [source_image]}` — single-turn edit
- `{"prompt": str, "images": [PreviousTurnOutput()]}` — later turn refers to an earlier turn's output (multi-turn editing)
- `[]` — skip this doc

### `process_request` payload shape

```python
{
    "messages": [{"role": "user", "content": [
        {"type": "image_path", "image_path": "/path/to/image.png"},
        {"type": "text", "text": "<judging question>"},
    ]}],
    "temperature": 0.6,
    "max_tokens": 32768,  # -1: no limit (the server decides)
}
```

Return one dict for a single judge call per doc, or `list[dict]` for multi-question scoring (e.g. GenEval2's per-VQA judging).

An image part is sent as JPEG quality 90 (`data:image/jpeg;base64,...`), or with the judge config's
`image_jpeg_quality: null` as the file's own bytes (`data:image/png;base64,...` for a PNG). It may carry
`"detail": "low"` (or `"high"`, `"auto"`), which tells an OpenAI model at what resolution to look at it; vLLM ignores it.
An `{"type": "image_url", "image_url": {"url": "data:..."}}` part is sent as it is, for a benchmark that encodes its
images itself. Other request keys a benchmark may set: `extra_body` (e.g.
`{"repetition_penalty": 1.05}`), `logprobs` and `top_logprobs`.

A reply that reaches `max_tokens` before it finishes reaches `process_results` empty, as a failed request's does,
unless its request asks for `logprobs` (GenEval2 scores its replies of 1 token by them): give the judge room for its
whole reply.

## YAML reference

```yaml
# required
benchmark: my_benchmark
dataset:
  path: org/dataset
  split: test
doc_to_generation_plan: !function utils.doc_to_generation_plan

# required for mllm_as_judge mode (all three together)
process_request:    !function utils.process_request
process_results:    !function utils.process_results
aggregate_results:  !function utils.aggregate_results

# optional
doc_is_judged: !function utils.doc_is_judged   # False for a document that is generated and not judged by design
task_type: t2i                   # default "t2i"; or "image_edit". Descriptive only: it says what the benchmark
                                 # tests and changes nothing in a run. Whether a request generates or edits is
                                 # decided per turn of the generation plan: a turn with `images` is an edit
reward_group_by:                 # fields for per-group reward breakdown
  - category
reward_overall_by: category      # overall_score = mean of the per-category scores, not of all docs (GenEval: tag)
judge_images_per_prompt: 1       # process_results scores at most this many images per prompt (DPG-Bench: 4); more
                                 # need eval_random_sample: true, or the launch file is rejected
judge_parse_retry_max_rounds: 0  # send a doc whose replies process_results could not use (num_parse_failed > 0,
                                 # or it raised) again, up to this many times: all its requests, or exactly those its
                                 # row lists in retry_request_indices (none for []); a judge config's
                                 # parse_retry_max_rounds overrides it
benchmark_args:                  # passed to all hooks; a launch file overrides them key by key
  temperature: 0.6
  max_tokens: 32768              # -1: no limit (the server decides)
dataset:
  name: default                  # HF dataset config name
  preserve_media_columns:        # keep PIL columns instead of paths
    - source_image
```

## Datasets

`dataset.path` accepts a HuggingFace dataset id or local data:

| `dataset.path` | Loaded as |
|---|---|
| `org/name` (HF hub id) | `datasets.load_dataset("org/name", name=..., split=...)` |
| `data.jsonl`, `prompts.csv`, `./data/rows.parquet`, `.json` | that file with the matching `datasets` builder (`json` / `csv` / `parquet`); `split` defaults to `train` |
| a directory written by `Dataset.save_to_disk` / `DatasetDict.save_to_disk` | `datasets.load_from_disk` |
| any other directory | `datasets.load_dataset(<dir>)`, which infers the format from the files inside |

Relative paths are resolved from the directory containing `benchmark.yaml`, so a benchmark with its own small data
file is self-contained:

```yaml
dataset:
  path: data.jsonl          # next to benchmark.yaml; one JSON object per line
```

A path that looks local (starts with `.`, `/` or `~`, or ends in a data-file extension) but does not exist is reported
as an error instead of being sent to the hub. `dataset.kwargs` is passed through to `datasets.load_dataset` (for
example `revision: <commit>` to pin a hub dataset; a full commit hash is enforced as for the
[built-in benchmarks](#built-in-benchmarks), a branch or tag is not, and a revision of digits only goes in quotes).

Image paths that hooks return — in a generation plan's `images` or as `image_path` parts of judge requests — may also
be relative to the benchmark directory (`"images/source_01.png"`); paths that do not exist there are left as they
are (relative to the working directory).

`dataset_limit` keeps the first N docs whose `doc_to_generation_plan` is not `[]`. Rows are decoded only as the loop
reaches them, so a small limit is fast even on large image datasets. A run that keeps no document at all fails:
`dataset_limit: 0`, or `benchmark_args` for which the hook returns `[]` for every row (two filters that no row
meets together, for example; the built-in benchmarks reject a name they do not have, see
[Partial runs](#partial-runs)).
The error gives the `benchmark_args` that differ from the benchmark's defaults.

Image columns (kept with `preserve_media_columns`) reach every hook as PIL images, as `datasets` decodes them. The
pipeline does not keep them decoded for the whole run: a plan image that is the doc's own image
(`"images": [doc["source_image"]]`) is decoded again for the batch that generates it, and each `process_request` /
`process_results` call gets the doc's images freshly opened. So memory does not grow with the dataset, but the image
objects differ between hook calls; do not rely on their identity (other changes a hook makes to `doc` persist). An
image a hook replaces (`doc["image"] = doc["image"].resize(...)`) is kept as the hook left it; do not draw on or
otherwise edit a dataset image in place — return an edited copy instead.

`!function utils.<name>` resolves the dotted path: it first looks for `utils.py` next to `benchmark.yaml`, then falls back to an absolute Python import. The resolved symbol must be callable.

## Conventions

These are the conventions of the built-in `utils.py` files; follow them for new ones too. Most exist to avoid quietly mis-counting failures.

**File layout**
- `from __future__ import annotations` as the first import
- Stdlib imports → constants (prompts, regexes, category lists) → `_`-prefixed helpers → hooks
- Only framework import allowed: `from img_eval.runtime_types import PreviousTurnOutput` (multi-turn editing only)

**System messages** use plain string content (`{"role": "system", "content": SYSTEM_PROMPT}`), not the array form.

**`_mean` helper** — `utils.py` imports nothing from the framework (see above), so files that average scores define it locally:
```python
def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
```

**Think-tag stripping** — at the top of every parse function that consumes VLM text:
```python
if "</think>" in text:
    text = text.split("</think>")[-1].strip()
```

**Arguments that name what to run** — a `benchmark_args` value that selects documents by name takes a list or a single name (`suites: uge` means `[uge]`; iterating the string would compare single characters). Keep the valid names in one constant, filter by it, and reject what is not in it: an empty list and an unknown name are errors that give the argument, the value and the valid names, so that an empty list never means "everything" in one benchmark and "nothing" in another, and a misspelt name among valid ones does not shrink the run unnoticed. `None` (the argument left out, or `null`) means no filter:
```python
def _selected(benchmark_args: dict[str, Any] | None, key: str, valid: Sequence[str]) -> set[str] | None:
    raw = (benchmark_args or {}).get(key)
    if raw is None:
        return None
    names = [str(item).strip() for item in (raw if isinstance(raw, list | tuple | set) else [raw])]
    unknown = [name for name in names if name not in valid]
    if not names or unknown:
        detail = f" (unknown: {unknown})" if unknown else " (leave the argument out to select all)"
        raise ValueError(f"my_benchmark benchmark_args.{key} must be one or more of {list(valid)}, got {raw!r}{detail}")
    return set(names)
```
Call it in `doc_to_generation_plan`, so that a wrong value fails at the first document, before any image is generated.

**Dataset field access** — apply `str()` / `.strip()` at the boundary (in `doc_to_generation_plan` / `process_request` / `process_results`), not in `aggregate_results`.

**Parse-failure policy: skip-and-don't-count.** A garbled judge response is *not* a 0 — that would inflate the denominator. Skip it and count it separately. If all parses fail, return `overall_score: None`. A benchmark that reproduces an official script may treat such replies as that script does (some score them 0), but still counts them.

```python
parsed_scores: list[float] = []
parse_failures = 0
for item in raw_results:
    score = _parse_score(str(item))
    if score is None:
        parse_failures += 1
        continue
    parsed_scores.append(score)

return {
    "overall_score": _mean(parsed_scores) if parsed_scores else None,
    "num_requests": len(raw_results),
    "num_parse_failed": parse_failures,
}
```

For VQA yes/no parsers, distinguish "answered no" (→ `0.0`) from "garbled" (→ `None`).

A reply your parser does not expect must not raise: a judge answers `N/A`, `null`, a negative or out-of-range score, or `1..0` now and then over thousands of requests. If `process_results` raises anyway, the run leaves that doc out of `aggregate_results`, writes the error to its `results.jsonl` row (`process_results_error`) and counts it in `summary.json` (`num_process_results_failed`); if it raises on every doc, the benchmark fails. A result that holds NaN or infinity is handled the same way: JSON cannot hold it, and it would carry into every average. Return `None` for a score that cannot be computed; a summary from `aggregate_results` that still holds NaN or infinity fails the benchmark, naming the key.

**Required keys**

`process_results` must include:
- `"overall_score"` (`float | None`, `None` when all parses failed)
- `"num_requests"` (`int`)
- `"num_parse_failed"` (`int`)

`aggregate_results` must include:
- `"overall_score"` (`float`, or `None` when the run cannot produce it: nothing was scored, or the formula needs a category the run did not cover; never a `0.0` nobody scored)
- `"num_evaluated"` (`int`, including unparseable)
- `"num_judge_requests"` (sum)
- `"num_judge_parse_failed"` (sum)

Filter out `None` scores before aggregating.

The framework completes every summary: `benchmark`, `num_expected_samples`, `num_missing_images` and `num_evaluated`
where the hook did not set them, and always `coverage`, the share of the documents that were to be scored that got
a score ([config.md](config.md#coverage)). A document counts as scored unless its `process_results` row says
`"overall_score": None`, so return `None` there for a document the scores leave out. A document that the
benchmark does not judge by design is not left out in this sense: name it with `doc_is_judged`.

**Don't**: `isinstance` guards on your own data (use `is None`); re-apply `str()` / `.strip()` / `float()` in `aggregate_results`; `round()` scores unless the official script does (let JSON handle precision); keep unused constants.

## Reference benchmarks

- `src/img_eval/benchmarks/drawbench/` — minimal reward-only (one hook, ~10 lines)
- `src/img_eval/benchmarks/geneval2/` — full MLLM-judge with multi-VQA scoring and per-group aggregation
- `src/img_eval/benchmarks/imgedit/` — image-edit task; its multi-turn documents chain turns with `PreviousTurnOutput` (generated, not judged)
- `src/img_eval/benchmarks/geneval/` — detector-style reward (delegates all scoring to `geneval_detector` backend; `utils.py` is a single 1-line hook)

## Built-in benchmarks

These benchmarks ship under `src/img_eval/benchmarks/`. Datasets are mirrored under the `shi-labs` organization
on the Hugging Face Hub to keep a single source, except Arena-T2I-Hard's official `lmarena-ai/Arena-T2I-Hard`
and Science-T2I's official `Jialuo21/Science-T2I`. Every
benchmark pins its dataset to a revision (`dataset.kwargs.revision` in its `benchmark.yaml`), so a run scores the
same documents whenever it is made. The pin is checked after loading: when the Hub cannot serve the pinned revision
(offline, no connection, a rate limit) the `datasets` library loads whatever revision its cache holds, and a
benchmark whose cache holds another one fails and says so; a run without the Hub works once the pinned revision is
in the cache. A mirror keeps the license of the data it copies, and so do the
judge prompts a benchmark takes from its official code: GenEval2 is CC BY-NC 4.0 (non-commercial), and RISEBench,
SpatialGenEval, TIIF-Bench and WISE state no license. [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) lists
every benchmark's source, commit and license.

`drawbench` and `geneval` are scored by reward models (`geneval` by `geneval_detector`, a port of its official
detector-based evaluation); the others by an MLLM judge ([judges.md](judges.md)). Each judged benchmark scores as its
official evaluation code (the Code column) does: the questions the judge is asked, how replies are parsed, the score
formulas, aggregation and headline number, and when the judge is asked again. The judge model and its decoding
settings (`benchmark_args`) are img_eval's, and a launch file can override them. Where a benchmark departs from its
official script in another way, the next section says how.

### Differences from the official scripts

The file and line references are to each benchmark's official code at the commit
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) names.

`geneval` is not scored by the official detector. The reward backend `geneval_detector`
([reward-models.md](reward-models.md)) applies GenEval's rubric (the include and exclude clauses, the confidence
thresholds 0.3 and, for counting, 0.9, the position rule, colours classified by CLIP ViT-L/14) to the detections of
Hugging Face's Mask2Former checkpoint `facebook/mask2former-swin-small-coco-instance`. The official
`evaluation/evaluate_images.py` runs the mmdet model `mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco`. The two models
and their post-processing are not the same code, so a score can differ from the one the official script gives the
same images.

`gedit` and `risebench` send the judge every image at its own size: neither the dataset's source or reference image
nor the model's output is resized. Their official scripts resize the images first. GEdit-Bench brings the source and
the edited image to an area of 512 x 512 pixels, keeping the aspect ratio (`run_gedit_score.py:35-38`); RISEBench
bounds every image to 768 pixels on its longer side (`gpt_eval.py:38`, `utils.py:86-92`). The judge sees other
pixels here, usually more, which can change its scores. `gedit` also gives no score to a document whose replies
still cannot be parsed after the one retry the official code makes; the official parser then puts a random score
from 0 to 10 in place of a reply without JSON (`viescore/utils.py:186-189`).

`risebench` follows the intent of two tests in `gpt_eval.py` that look for a column of the data where they mean an
item's value:
- `'reasoning_wo_ins' in item` (`:200`) is true for every item, so the official script asks all 51 logical items
  that have a reference image the question without the instruction. img_eval asks it of the 22 items the data marks
  `reasoning_wo_ins` and asks the other 29 the question with the instruction.
- `row['consistency_free']` (`:289`) is true for every temporal, causal and spatial item (an unmarked item holds
  NaN there), so the official script weights all of them as consistency-free: 0.2 x plausibility + 0.8 x reasoning.
  img_eval uses these weights for the 7 items the data marks, which get no consistency question, and
  0.3 x consistency + 0.5 x reasoning + 0.2 x plausibility for the others.

The first changes what 29 documents are asked and so `overall_score`, the Accuracy; the second changes only
`score_origin` and `score_percentage`.

`dpgbench` puts the official questions to a chat judge (each with ` Please answer yes or no.` appended) where
`compute_dpg_bench.py` asks an mPLUG VQA model, and scores the answers the same way. Two more things differ:
- the official loader skips the first row of its question file (`:72-74`), the first question of the prompt
  `partiprompts97`. Eight of that prompt's questions depend on it, so the lookup of their parent fails (`:146`) and
  the script drops the prompt (`:213-215`): it averages 1,064 prompts. img_eval asks all 14,392 questions and
  averages the 1,065 prompts.
- `l1_category_scores` and `l2_category_scores` pool the answers for every image of a prompt. The official script
  keeps those of the last image of its 2 x 2 grid only (`:138`, `:161`).

`t2icompbench` asks the questions of `MLLM_eval/gpt4v_eval.py` without their defects:
- every category gets its own question. The official test `category == "spatial" or "3d_spatial"` (`:154`) is always
  true, so the non-spatial, numeracy and complex prompts are judged with the spatial question, and their own
  questions (`:170-215`) are never sent.
- the complex question contains the prompt. The official text is not an f-string and sends `{prompt_name}` as it is
  written (`:204-206`).
- the instruction around the scoring criteria is reworded. It reads "Give a score according to the following
  criteria:" for "Give a score from 0 to 100, according the criteria:" (the criteria that follow are numbered 1 to 4
  or 1 to 5), "if there is <noun phrase>" for "if there is a <noun phrase>" (the phrase has its own article), and
  drops "and your previous answer" (numeracy and complex: there is one request, hence no previous answer) and the
  runs of spaces that the official line continuations leave in the text. The criteria themselves are the official
  ones.
- the noun phrases of the color, shape and texture prompts come with the dataset, extracted with the spaCy versions
  the official code pins. A phrase's adjectives are its words other than the noun and the articles. The official
  script cuts the noun and the articles out of the phrase by string replacement (`:130-133`), which gives another
  string for 436 of the 2,122 phrases ("yellow bananas": "yellows"; "A green bathroom": "A green"). 147 phrases
  have no adjective ("a canary"), and their criteria read "color is ." where the official ones read "color is a.".

The official script prints one average per category; `overall_score`, their unweighted mean, is img_eval's.

`arenat2ihard` uses the official code's individual check mode (one judge call per question), not its default oneshot
mode, which builds each request from the answers to the previous ones; img_eval sends a doc's requests in one round.

`lpdbench` scores the probability of "Yes" as the judge's first reply token (official: the full softmax; here the
judge's top-20 logprobs), like `geneval2`: its judge must answer without thinking first. A reply that starts with
anything else scores about 0, so when half of the replies or more do, either benchmark fails and says to turn the
judge's thinking off; the official scripts score such replies as they come. LPD-Bench's official script also
reports an aesthetic score (Aesthetic Predictor V2.5), which img_eval does not compute.

`imgedit` has three suites (`benchmark_args.suites`). `basic` gives `overall_score`, the mean of its edit types'
scores, and `uge` gives `uge_score`. The official UGE prompt asks for a score, but its response format lists a "Brief
reasoning" line only, while the official parser reads a score from a line of the form `<label>: <number>`: a judge
that follows the format gives no score. img_eval adds the line `Score: A number from 1 to 5.` to that format, in the
words of the basic prompts, and changes nothing else in the prompt. The official parser also finds no score in
`Score: 4 (Good)`, a form the official readme's own sample replies have and judges write now and then. In a reply
where it finds no score, img_eval therefore reads a score line once more, in both suites, when its number is
followed by a remark in parentheses that holds no digit, by a closing period, or by both (`Score: 4 (Good).`).
Nothing else after the number counts: a second number, a fraction (`4/5`), a range (`4-5`), a decimal (`4.5`) and
words outside parentheses give no score, and a line is a score line only as officially, a label, one `: ` and the
value, so a score inside the reasoning sentence is not read. A reply the official parser scores keeps exactly its
value. A reply without a score line is left out and counted, as the official scripts leave it out.
`uge_score` is the mean of 47 documents, each judged once by a judge that samples its
reply, so it moves by a few tenths between runs on the same images: in repeated judgings of one model's images it
ranged from 3.68 to 3.98, with 19 to 29 of the 47 documents changing score. The `multiturn` documents are generated turn by turn (each turn edits the previous
turn's output) and not judged: the official benchmark has no evaluation script for them and judges them by hand.
`results.jsonl` marks them `manual_review_required`, `summary.json` counts them in `num_multiturn_not_judged`, and
their images stay in `gen/` (`doc-<id>_p<turn>-<sample>.png`). They were not to be scored, so `coverage` leaves them
out: a default run that scores its 784 basic and UGE documents reports 1.0, with `num_not_judged: 30`. A reward
model, which asks no judge, scores every turn's image with that turn's instruction.

### Partial runs

`dataset_limit: N` runs the first N documents in dataset order, and most datasets are ordered by category, so a small
limit (the launch files in `configs/models/` use one for a quick demo) sees a single category. `benchmark_args` that
select documents (`categories`, `tasks`, `suites`, `subsets`, `dimensions`, ...) restrict a run in the same way.
Each takes a list of names or a single name. An empty list, and a name the benchmark does not have, fail the run at
its first document with an error that lists the valid names; leave the argument out to run everything.
`coverage` does not show this: it is relative to the documents of the run ([config.md](config.md#coverage)).

`wise` needs every category for its `overall_score` and reports `null` without them. The others in the table below
average over categories and report the mean of those the run has, which is then not the benchmark's headline number:

| Benchmark | `overall_score` in a run that misses categories | `dataset_limit` that reaches every category |
|---|---|---|
| `wise` | `null`: the WiScore weights all six categories (CULTURE, TIME, SPACE, BIOLOGY, PHYSICS, CHEMISTRY). The categories that were run have their own scores in the summary. | 868 of 1,000 documents |
| `lpdbench` | `null` unless each of its three question categories has a score. Every prompt has questions of all three, so any limit reaches them. | 1 |
| `imgedit` | The mean of the edit types the run has; `null` without a document of the `basic` suite. `uge_score` is `null` without a UGE document. | 715 of 814 for the nine edit types; 738 for UGE as well |
| `gedit` | The mean of the task types the run has English documents of. Without an English document: the same for the first language the run has (`headline_language` names it). | 41 for an English document; 1,173 of 1,212 for English documents of all 11 task types |
| `geneval` | The mean of the task accuracies the run has. | 454 of 553 |
| `t2icompbench` | The mean of the categories the run has. | 2,101 of 2,400 |
| `t2icorebench` | The mean of the dimensions the run has; `composition_mean_score` and `reasoning_mean_score` are `null` without a dimension of theirs. | 991 of 1,080 |
| `tiifbench` | For each prompt length, the mean of the categories the run has; then the mean of the two lengths. | 2,123 of 2,538 |

The other benchmarks average over documents or images (`arenat2ihard`, `commonsenset2i`, `dpgbench`, `drawbench`,
`geneval2`, `longbencht2i`, `risebench`, `sciencet2i`, `spatialgeneval`): a partial run gives the score of the
documents it ran. With a reward model, every benchmark's `overall_score` is the mean over the documents scored,
except `geneval`'s, the mean of the task scores the run has.

The limits are positions in the order of the dataset revision each benchmark pins.

### Papers, code and datasets

| Benchmark | Task | Paper | Code | Dataset |
|---|---|---|---|---|
| `arenat2ihard` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2606.31711-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.31711) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/banyuanhao/Arena-T2I-Hard) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/lmarena-ai/Arena-T2I-Hard) |
| `commonsenset2i` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2406.07546-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2406.07546) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/zeyofu/Commonsense-T2I) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/CommonsenseT2I) |
| `dpgbench` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2403.05135-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2403.05135) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/TencentQQGYLab/ELLA) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/DPG-Bench) |
| `drawbench` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2205.11487-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2205.11487) | | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/DrawBench) |
| `gedit` | Edit | [![arXiv](https://img.shields.io/badge/arXiv-2504.17761-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.17761) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/stepfun-ai/Step1X-Edit) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/GEdit) |
| `geneval` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2310.11513-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2310.11513) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/djghosh13/geneval) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/GenEval) |
| `geneval2` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2512.16853-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2512.16853) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/facebookresearch/GenEval2) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/GenEval2) |
| `imgedit` | Edit | [![arXiv](https://img.shields.io/badge/arXiv-2505.20275-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.20275) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/PKU-YuanGroup/ImgEdit) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/ImgEdit) |
| `longbencht2i` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2505.24787-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.24787) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/yczhou001/LongBench-T2I) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/LongBench-T2I) |
| `lpdbench` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2511.20251-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2511.20251) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/basiclab/PromptMoG) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/LPD-Bench) |
| `risebench` | Edit | [![arXiv](https://img.shields.io/badge/arXiv-2504.02826-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.02826) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/PhoenixZ810/RISEBench) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/RISEBench) |
| `sciencet2i` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2504.13129-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.13129) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/Jialuo-Li/Science-T2I) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/Jialuo21/Science-T2I) |
| `spatialgeneval` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2601.20354-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2601.20354) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/AMAP-ML/SpatialGenEval) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/SpatialGenEval) |
| `t2icompbench` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2307.06350-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2307.06350) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/Karine-Huang/T2I-CompBench) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/T2I_CompBench) |
| `t2icorebench` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2509.03516-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.03516) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/KlingTeam/T2I-CoReBench) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/T2I-CoReBench) |
| `tiifbench` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2506.02161-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.02161) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/A113N-W3I/TIIF-Bench) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/TIIF-Bench) |
| `wise` | T2I | [![arXiv](https://img.shields.io/badge/arXiv-2503.07265-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.07265) | [![GitHub](https://img.shields.io/badge/GitHub-code-181717?logo=github&logoColor=white)](https://github.com/PKU-YuanGroup/WISE) | [![🤗](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-FFD21E)](https://huggingface.co/datasets/shi-labs/WISE) |
