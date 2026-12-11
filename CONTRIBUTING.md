# Contributing to ImgEval

Pull requests that add model adapters, benchmarks or reward backends are welcome. This page lists the setup, the
rules a pull request follows, and the checks to run before you open one.

## Setup

```bash
python -m pip install -e ".[dev]" -c constraints-gpu-py312.txt   # Python 3.12; see README → Installation
python -m compileall src tests && python -m ruff check src tests examples && pytest -q
```

The second line is what CI runs; it needs no GPU. On Python 3.11, install without the constraints file.

## Where things live

The package uses the src layout: `src/img_eval/config.py` is `img_eval.config`.

| Path | Contents |
|---|---|
| `src/img_eval/models/` | Model adapters, one file each; helpers they share are in `_`-prefixed modules |
| `src/img_eval/inference/` | Adapter framework: `BaseImageModel`, registry, factory |
| `src/img_eval/benchmarks/<name>/` | One benchmark: `benchmark.yaml` + `utils.py` |
| `src/img_eval/evaluators/rewards/` | Reward backends, one file each |
| `src/img_eval/evaluators/reward_*.py` | Reward framework: `BaseRewardModel`, registry, factory |
| `src/img_eval/cli.py`, `config.py`, `pipeline/` | CLI, launch-config schema, generation and evaluation stages |
| `src/img_eval/version.py` | The version, written once: the package metadata, `img_eval --version` and the run manifests read it |
| `examples/` | Templates: `model.py`, `benchmark.py` + `benchmark.yaml`, `reward.py` |
| `configs/models/`, `configs/eval/` | One launch config per model; judge and reward configs |

## Rules for the core

- The core stays benchmark- and model-agnostic: no benchmark- or model-specific branches in `cli.py`, `config.py` or
  `pipeline/`. Such logic lives in the benchmark's `utils.py` / `benchmark.yaml` or in the adapter, and
  benchmark-specific judging logic stays out of `src/img_eval/evaluators/mllm/`.
- No central registration: models, benchmarks and reward backends are discovered from their directories. Do not add
  import wiring for them.
- `import img_eval.cli` does not import torch. Import torch and heavy or optional packages in adapters and reward
  backends, so a missing package affects only the plugin that needs it.
- A run bundle's directories are built only in `src/img_eval/cli_paths.py`; other code is handed a directory and
  writes its files into it.

## Adding a model adapter

Guide: [docs/models.md](docs/models.md); template: [`examples/model.py`](examples/model.py).

- A model that runs as a diffusers pipeline needs only a config (`adapter: diffusers` with `pipeline_class`), and an
  API model only `adapter: openai_compatible`. Prefer these, or a preset in `generic_diffusers.py`, to a new class.
- An adapter subclasses `BaseImageModel` and registers with `@register_image_model("name")`, the name as a string
  literal: a run finds the adapter's file by scanning for it.
- The class has exactly two methods, `__init__` and `generate` (plus `close()` only to release background
  resources). Helper logic lives in module-level functions with a `_` prefix.
- `generate()` handles text-to-image and editing, branching on `request.conditioning_images`; a model that cannot
  edit raises an error for edit requests.
- Add `configs/models/<name>.yaml`, a ready-to-run launch config whose header lists the variants and any setup steps,
  a row in the table of docs/models.md, and the new count in README.md (`tests/test_docs_consistency_e2e.py` checks
  both).
- Code adapted from another project keeps that project's copyright notice in a comment above it, with the source
  URL, and gets a row in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Do not copy code that has no license.

## Adding a benchmark

Guide: [docs/benchmarks.md](docs/benchmarks.md); template: [`examples/benchmark.py`](examples/benchmark.py) +
[`examples/benchmark.yaml`](examples/benchmark.yaml).

- Each benchmark is a `benchmark.yaml` + `utils.py` pair: `doc_to_generation_plan` always, plus `process_request`,
  `process_results` and `aggregate_results` for judge scoring (a reward-scored benchmark needs only the first).
- The public functions of `utils.py` are exactly the hooks that its `benchmark.yaml` declares
  (`!function utils.<name>`); prefix every other function with `_`.
- Defaults (decoding settings, categories, ...) go in the `benchmark_args` of `benchmark.yaml`.
- Follow the conventions in [docs/benchmarks.md](docs/benchmarks.md#conventions): count replies the parser cannot
  use instead of scoring them 0, and return the required keys.
- Check it on CPU in seconds with `img_eval check-benchmark path/to/your_benchmark`.
- A built-in benchmark also needs a row in the table of docs/benchmarks.md and the new count in README.md. If it
  reproduces an official evaluation script, add a parity test like `tests/test_official_parity_wise_e2e.py`, whose
  expected values were computed with the official code at a pinned upstream commit.
- Name the official repository and commit at the top of `utils.py`, and add a row to
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): the official code and its license, what the benchmark takes from
  it, and where the data comes from (`tests/test_docs_consistency_e2e.py` checks the row and the commit).

## Adding a reward backend

Guide: [docs/reward-models.md](docs/reward-models.md); template: [`examples/reward.py`](examples/reward.py).

- A backend is one file named after it (`src/img_eval/evaluators/rewards/<name>.py`, which a run imports by that
  name). It subclasses `BaseRewardModel`, registers with `@register_reward_model("<name>", ...)`, declaring the
  inference backends it supports (`accelerate`, `openai`), and gets a profile in `configs/eval/reward.yaml`.
- A built-in backend also needs a row in the table of docs/reward-models.md and the new count in README.md.

## Tests

Prefer end-to-end tests (a launch config, a benchmark run) to granular unit tests, and add one under `tests/` for
any new code path. Write files under pytest's `tmp_path`. Pytest is configured in `pyproject.toml` (there is no
`conftest.py`). Run one file or one test with `pytest tests/test_cli_validation_e2e.py -q` or
`pytest tests/<file>.py::<test_name> -q`. Heavy real-model tests are opt-in:
`IMG_EVAL_RUN_REAL_E2E=1 pytest -m real_e2e`.

`tests/golden_support.py` holds what tests share: `write_launch` and `run_cli` (a launch file, and the CLI run on
it), and `chat_server`, a fake OpenAI-compatible server for tests of judges and of reward models served over an
API: give it a function that answers each request, and read the requests it received afterwards. Use it instead
of a server of the test's own. `write_hub_cache_entry` writes what `datasets` leaves in its cache for one revision
of a Hub dataset, for tests of what is loaded when the Hub cannot serve it.

Snapshot tests pin what users and plugin authors rely on; the snapshots live in `tests/golden/expected/`:

- `tests/test_golden_runs_e2e.py` runs the real CLI on CPU with the `dummy` model, the `dummy` reward
  backend and a fake judge server over the fixture benchmarks in `tests/golden/benchmarks/`, and
  compares the run bundles. A probe benchmark records what the framework passes to each hook.
- `tests/test_plugin_contracts_e2e.py` pins the plugin API (import paths, signatures, fields), the
  launch YAML schema, and the settings every `configs/models/*.yaml` hands to its adapter and evaluator.
- `tests/test_builtin_benchmarks_golden_e2e.py` (opt-in, needs the benchmark datasets and the full base
  install) runs all built-in benchmarks on their first 3 docs:
  `IMG_EVAL_TEST_DATASET_DIR=<hf dataset cache> pytest -m benchmark_data`.

If you change one of these on purpose, regenerate with `IMG_EVAL_UPDATE_GOLDEN=1 pytest <test file>`
and include the snapshot diff in your PR.

## Continuous integration

`.github/workflows/ci.yml` runs compileall, ruff and pytest on Python 3.11 and 3.12 for every push to
`main` and every pull request, on CPU with `requirements-ci.txt` (a subset of the base dependencies: no vLLM,
no flash-attn, none of the packages only single adapters or backends need). Reproduce it locally with:

```bash
python -m pip install -r requirements-ci.txt && python -m pip install -e . --no-deps
python -m compileall -q src tests && python -m ruff check src tests examples && pytest -q
```

## Dependency changes

The base install runs every built-in model on every built-in benchmark, including the local vLLM judge; there are
no per-model extras. Only reward backends whose dependencies are large or conflict with the base get an extra
(`reward-hpsv3`, `reward-imagereward`). `pyproject.toml` explains each version pin in a comment.

A version change can break adapters you did not touch (a vLLM release that pulls a new torch breaks the
flash-attn wheel; a diffusers release removes symbols vendored repos import). So a dependency PR:

- changes pins only, never together with an adapter or benchmark change;
- regenerates `constraints-gpu-py312.txt`, the GPU stack img_eval is tested with, with the `uv pip compile` command
  in its first lines, and includes the diff;
- says which configs it ran on a GPU, if any. Before merging, maintainers run the canary configs: `sana` (diffusers
  baseline), `flux`, `qwen_image`, `bagel` (flash-attn), `show_o2` (sensitive to diffusers changes), and one
  local-judge run (for example `wise` with `judge_local.yaml`).

## Style

- Python 3.11+, 4-space indentation, lines of at most 120 characters; ruff rules `E`, `F`, `I`, `UP` (target py311).
- `from __future__ import annotations` at the top of every module.
- Explicit type hints with built-in generics (`list[str]`, `dict[str, Any]`, `X | None`); typing-only imports go
  under `if TYPE_CHECKING:`.
- Absolute imports (`from img_eval...`) across packages; relative imports only within a tightly coupled package.
- `pathlib.Path` for paths.
- Pydantic v2 models with `ConfigDict(extra="forbid")`, except the `generation` section (`extra="allow"`), whose
  model-specific keys pass through to the adapter.
- `logging.getLogger(__name__)` for logging; no `print`.
