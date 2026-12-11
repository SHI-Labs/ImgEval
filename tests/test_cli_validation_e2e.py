from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from img_eval import cli as cli_module
from img_eval.benchmarks.manager import get_benchmark_defaults
from img_eval.config import (
    JudgeConfig,
    LaunchConfig,
    PipelineRunEvaluationConfig,
    PipelineRunFileConfig,
    RunConfig,
    load_launch_config,
    parse_benchmark_names,
)
from img_eval.utils.io import load_yaml
from tests.golden_support import CONFIG_ROOT, REPO_ROOT, run_cli, write_launch


def test_judge_config_accepts_remote_api_pool() -> None:
    cfg = JudgeConfig.model_validate(
        {
            "backend": "remote",
            "api_pool": [
                {
                    "model": "Qwen/Qwen3.5-27B",
                    "base_url": "http://127.0.0.1:8080/v1",
                    "api_key": "EMPTY",
                    "batch_size": 64,
                    "max_retries": 3,
                    "request_timeout": 300,
                },
                {
                    "model": "Qwen/Qwen3.5-27B",
                    "base_url": "http://127.0.0.1:8081/v1",
                    "api_key": "EMPTY",
                    "batch_size": 64,
                    "max_retries": 3,
                    "request_timeout": 300,
                },
            ],
        }
    )

    remote_apis = cfg.remote_api_configs()
    assert len(remote_apis) == 2
    assert remote_apis[0].base_url == "http://127.0.0.1:8080/v1"
    assert remote_apis[1].base_url == "http://127.0.0.1:8081/v1"


def test_judge_config_rejects_local_backend_with_api_pool() -> None:
    with pytest.raises(ValueError, match=r"api_pool is only valid"):
        JudgeConfig.model_validate(
            {
                "backend": "local",
                "api_pool": [
                    {
                        "model": "Qwen/Qwen3.5-27B",
                        "base_url": "http://127.0.0.1:8080/v1",
                    }
                ],
            }
        )


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    """`img_eval --version` and the package metadata take the version from img_eval/version.py, as the manifests
    do (tests/test_generation_seeding_e2e.py)."""
    from img_eval.version import __version__

    with pytest.raises(SystemExit) as exit_info:
        cli_module.build_parser().parse_args(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"img_eval {__version__}\n"

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" not in pyproject["project"] and pyproject["project"]["dynamic"] == ["version"]
    assert pyproject["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "img_eval.version.__version__"}


def test_cli_rejects_missing_evaluation_benchmark(tmp_path: Path) -> None:
    config_path = tmp_path / "missing_benchmark.yaml"
    config_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "general:",
                "  num_gpu: 1",
                "evaluation:",
                "  dataset_limit: 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"evaluation\.benchmark"):
        load_launch_config(config_path)


def test_cli_rejects_negative_dataset_limit(tmp_path: Path) -> None:
    config_path = tmp_path / "negative_eval_size.yaml"
    config_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "evaluation:",
                "  benchmark: wise",
                "  dataset_limit: -2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"evaluation\.dataset_limit"):
        load_launch_config(config_path)


def test_a_dataset_limit_of_zero_is_rejected_when_the_launch_file_is_loaded(tmp_path: Path) -> None:
    """0 selects no document; the run used to find that out when it began to generate, after loading the dataset."""
    launch = write_launch(tmp_path, [], benchmarks="wise", dataset_limit=0)
    with pytest.raises(ValueError, match=r"evaluation\.dataset_limit: 0 selects no document"):
        load_launch_config(launch)

    proc = run_cli(launch, expect_success=False)
    assert proc.returncode == 2, proc.stderr
    assert proc.stderr.endswith(
        "error: evaluation.dataset_limit: 0 selects no document. Set -1 for every document, or the number of "
        "documents to run.\n"
    )
    assert not (tmp_path / "out").exists() and not (tmp_path / "datasets").exists()  # nothing was loaded or run


def test_cli_evaluation_eval_random_sample_defaults_false_and_parses_true(tmp_path: Path) -> None:
    default_path = tmp_path / "eval_random_sample_default.yaml"
    default_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "evaluation:",
                "  benchmark: wise",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                "      config_path: judge_shared.yaml",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert load_launch_config(default_path, config_root=CONFIG_ROOT).runs[0].eval_random_sample is False

    true_path = tmp_path / "eval_random_sample_true.yaml"
    true_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "evaluation:",
                "  benchmark: wise",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                "      config_path: judge_shared.yaml",
                "  eval_random_sample: true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert load_launch_config(true_path, config_root=CONFIG_ROOT).runs[0].eval_random_sample is True


def test_cli_rejects_eval_random_sample_in_generation_section(tmp_path: Path) -> None:
    config_path = tmp_path / "eval_random_sample_in_generation.yaml"
    config_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "  eval_random_sample: true",
                "evaluation:",
                "  benchmark: wise",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"generation section contains non-generation fields"):
        load_launch_config(config_path)


def test_cli_rejects_non_positive_generation_batch_size(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid_batch_size.yaml"
    config_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "  batch_size: 0",
                "evaluation:",
                "  benchmark: wise",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"batch_size"):
        load_launch_config(config_path)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "generation:\n  model_name: dummy\n   model_path: none\n",
            "launch.yaml is not valid YAML (line 3, column 14): mapping values are not allowed here\n",
        ),
        (
            "generation: {model_name: dummy, model_path: none}\nevaluation: {benchmark: 5}\n",
            "error: evaluation.benchmark must be a string or list, got int\n",
        ),
        (
            "generation: {model_name: dummy}\nevaluation: {benchmark: wise, dataset_limit: -5}\n"
            "general: {skip_evaluation: true, colour: red}\n",
            "error: generation.model_path: Field required\n"
            "general.colour: Extra inputs are not permitted\n"
            "evaluation.dataset_limit: Input should be greater than or equal to -1 (got -5)\n",
        ),
    ],
)
def test_cli_reports_a_launch_file_mistake_in_one_line_per_problem(tmp_path: Path, text: str, message: str) -> None:
    """Malformed YAML, a benchmark that is not a name and any key the schema rejects end the same way: one line per
    problem and exit status 2, without a traceback and without pydantic's four-line report."""
    launch = tmp_path / "launch.yaml"
    launch.write_text(text, encoding="utf-8")
    proc = run_cli(launch, expect_success=False)
    assert proc.returncode == 2, proc.stderr
    assert proc.stderr.endswith(message), proc.stderr
    assert "Traceback" not in proc.stderr and "validation error" not in proc.stderr


def test_a_malformed_evaluator_config_is_a_launch_file_error_too(tmp_path: Path) -> None:
    judge = tmp_path / "judge.yaml"
    judge.write_text("backend: remote\napi: [unclosed\n", encoding="utf-8")
    launch = write_launch(tmp_path, ["    mllm_as_judge_config:", f"      config_path: {judge}"], benchmarks="wise")
    with pytest.raises(ValueError, match=r"judge\.yaml is not valid YAML \(line 3, column 1\)"):
        load_launch_config(launch)


def test_shipped_evaluator_configs_are_found_from_any_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative config_path is looked up in <config root>/eval/ first (configs/ of the current directory for a
    launch file that lies elsewhere), then in configs/eval/ of the checkout the installed package runs from. So the
    README's quick start works from any directory, and a config of one's own still wins."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    quick_start = tmp_path / "my_run.yaml"
    quick_start.write_text(re.search(r"```yaml\n(generation:.*?)```", readme, flags=re.S).group(1), encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    reward = load_launch_config(quick_start).runs[0].reward_model
    assert reward is not None and reward.backend == "geneval_detector"

    # Run like a user would: an absolute path to the launch file, from a directory that has no configs/.
    evaluator = ["    reward_model_config: {backend: dummy, config_path: reward.yaml}"]
    run_cli(write_launch(tmp_path, evaluator), cwd=elsewhere)
    assert len(list((tmp_path / "out").rglob("eval_dummy/summary.json"))) == 3

    # configs/eval/ of the current directory comes first.
    launch = write_launch(tmp_path, evaluator, benchmarks="drawbench")
    own = elsewhere / "configs" / "eval"
    own.mkdir(parents=True)
    (own / "reward.yaml").write_text("dummy:\n  inference_backend: accelerate\n  batch_size: 3\n", encoding="utf-8")
    assert load_launch_config(launch).runs[0].reward_model.batch_size == 3

    # A file that is in neither place: the error names both. A wheel has no configs/, so there it names one.
    launch.write_text(launch.read_text(encoding="utf-8").replace("reward.yaml", "no_such.yaml"), encoding="utf-8")
    with pytest.raises(FileNotFoundError) as missing:
        load_launch_config(launch)
    assert f"there is no {own / 'no_such.yaml'} or {CONFIG_ROOT / 'eval' / 'no_such.yaml'}" in str(missing.value)
    monkeypatch.setattr("img_eval.config._checkout_eval_dir", lambda: None)
    with pytest.raises(FileNotFoundError) as missing:
        load_launch_config(launch)
    assert str(missing.value).endswith(f"but there is no {own / 'no_such.yaml'}")


def test_a_remote_api_without_a_key_is_rejected_when_the_launch_file_is_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A remote judge or reward API needs a key for every endpoint: its own api_key or OPENAI_API_KEY. A run without
    one used to generate every image first and fail when evaluation started."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    endpoint = "{model: m, base_url: 'http://127.0.0.1:9/v1'"
    (tmp_path / "no_key.yaml").write_text(f"backend: remote\napi: {endpoint}}}\n", encoding="utf-8")
    (tmp_path / "pool.yaml").write_text(
        f"backend: remote\napi_pool:\n  - {endpoint}, api_key: EMPTY}}\n  - {endpoint}}}\n", encoding="utf-8"
    )
    (tmp_path / "keyed.yaml").write_text(f"backend: remote\napi: {endpoint}, api_key: EMPTY}}\n", encoding="utf-8")
    (tmp_path / "reward.yaml").write_text(
        "unifiedreward: {inference_backend: openai, config_path: no_key.yaml}\n", encoding="utf-8"
    )

    def launch(evaluator: str, skip_evaluation: bool = False) -> Path:
        path = tmp_path / "launch.yaml"
        path.write_text(
            "generation: {model_name: dummy, model_path: none}\n"
            f"general: {{skip_evaluation: {str(skip_evaluation).lower()}, output_dir: {tmp_path / 'out'}}}\n"
            f"evaluation: {{benchmark: wise, evaluator_config: {{{evaluator}}}}}\n",
            encoding="utf-8",
        )
        return path

    def judge(name: str) -> str:
        return f"mllm_as_judge_config: {{config_path: {tmp_path / name}}}"

    reward = f"reward_model_config: {{backend: unifiedreward, config_path: {tmp_path / 'reward.yaml'}}}"
    judge_keys = "mllm_as_judge.api.api_key / mllm_as_judge.api_pool[*].api_key"
    for evaluator, message in (
        (judge("no_key.yaml"), f"Remote judge API key is required but not configured. Set {judge_keys} or"),
        (judge("pool.yaml"), f"Remote judge API key is required but not configured. Set {judge_keys} or"),
        (reward, "Reward model API key is required but not configured. Set reward_model.openai.api.api_key or"),
    ):
        with pytest.raises(ValueError, match=re.escape(message)):
            load_launch_config(launch(evaluator))
    # A key in the config, a run that does not evaluate, and a server that img_eval starts itself need nothing more.
    assert load_launch_config(launch(judge("keyed.yaml"))).runs
    assert load_launch_config(launch(judge("no_key.yaml"), skip_evaluation=True)).runs
    local = launch("mllm_as_judge_config: {config_path: judge_local.yaml}")
    assert load_launch_config(local, config_root=CONFIG_ROOT).runs

    proc = run_cli(launch(judge("no_key.yaml")), expect_success=False)
    assert proc.returncode == 2, proc.stderr
    assert "OPENAI_API_KEY" in proc.stderr and "api_key: EMPTY" in proc.stderr
    assert not (tmp_path / "out").exists()  # nothing was generated

    monkeypatch.setenv("OPENAI_API_KEY", "key-from-the-environment")
    for evaluator in (judge("no_key.yaml"), judge("pool.yaml"), reward):
        assert load_launch_config(launch(evaluator)).runs


def test_an_unknown_adapter_name_is_rejected_when_the_launch_file_is_loaded(tmp_path: Path) -> None:
    """A model_name (or adapter) that no adapter registers used to fail when the model was built, after the dataset
    was loaded, with exit status 1. The names are read from the adapter files: no adapter is imported for the check."""

    def launch(generation: str) -> Path:
        path = tmp_path / "launch.yaml"
        path.write_text(
            f"generation: {{{generation}, model_path: none}}\n"
            f"general: {{skip_evaluation: true, output_dir: {tmp_path / 'out'}}}\n"
            "evaluation: {benchmark: wise}\n",
            encoding="utf-8",
        )
        return path

    unknown = r"Unsupported generation\.model_name='nosuchmodel'.*Available adapters: .*flux"
    with pytest.raises(ValueError, match=unknown):
        load_launch_config(launch("model_name: nosuchmodel"))
    with pytest.raises(ValueError, match=r"Unsupported generation\.adapter='nosuchadapter'\. Available adapters: "):
        load_launch_config(launch("model_name: mine, adapter: nosuchadapter"))
    # A free model_name with a registered adapter, and a class of the user's own (checked when it is imported).
    assert load_launch_config(launch("model_name: mine, adapter: diffusers")).runs[0].adapter == "diffusers"
    assert load_launch_config(launch("model_name: mine, adapter: 'my_pkg.my_module:MyModel'")).runs
    assert load_launch_config(launch("model_name: 'my_pkg.my_module:MyModel'")).runs

    proc = run_cli(launch("model_name: nosuchmodel"), expect_success=False)
    assert proc.returncode == 2, proc.stderr
    assert "error: Unsupported generation.model_name='nosuchmodel'" in proc.stderr and "dummy, " in proc.stderr
    assert not (tmp_path / "out").exists()  # nothing ran

    imported = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from img_eval.config import load_launch_config; load_launch_config(sys.argv[1]); "
            "adapters = sorted(name for name in sys.modules if name.startswith('img_eval.models.')); "
            "print(adapters, 'torch' in sys.modules)",
            str(launch("model_name: flux")),
        ],
        capture_output=True, text=True, check=True,
    )
    assert imported.stdout.strip() == "[] False"


def test_output_format_is_checked_when_the_launch_file_is_loaded(tmp_path: Path) -> None:
    """An unsupported image format stops img_eval at once (exit status 2), not when the first benchmark starts to
    generate, after its dataset has been loaded."""

    def launch(output_format: str) -> Path:
        path = tmp_path / "launch.yaml"
        path.write_text(
            "generation: {model_name: dummy, model_path: none, output_format: " + output_format + "}\n"
            f"general: {{skip_evaluation: true, output_dir: {tmp_path / 'out'}}}\n"
            "evaluation: {benchmark: 'drawbench, wise'}\n",
            encoding="utf-8",
        )
        return path

    assert [run.output_format for run in load_launch_config(launch("WebP")).runs] == ["webp", "webp"]
    with pytest.raises(ValueError, match=r"output_format\n\s+Input should be 'png', 'jpeg' or 'webp'"):
        load_launch_config(launch("jpg"))

    proc = run_cli(launch("bmp"), expect_success=False)
    assert proc.returncode == 2, proc.stderr
    assert "Input should be 'png', 'jpeg' or 'webp'" in proc.stderr and "Traceback" not in proc.stderr
    assert not (tmp_path / "out").exists()  # nothing ran


def test_a_launch_file_is_the_only_source_of_its_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """What a launch file leaves out takes the documented default; no other file in the config root adds settings
    (a common.yaml there is not read)."""
    monkeypatch.chdir(tmp_path)
    config_root = tmp_path / "configs"
    runs_dir = config_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (config_root / "common.yaml").write_text(
        "model:\n  batch_size: 3\n  seed: 7\nbenchmark:\n  dataset_dir: shared/datasets\n", encoding="utf-8"
    )

    def load(*general: str) -> RunConfig:
        launch_path = runs_dir / "smoke.yaml"
        launch_path.write_text(
            "\n".join(
                [
                    "generation:",
                    "  model_name: flux",
                    "  model_path: black-forest-labs/FLUX.2-klein-4B",
                    "general:",
                    "  skip_evaluation: true",
                    *general,
                    "evaluation:",
                    "  benchmark: wise",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (run,) = load_launch_config(launch_path).runs
        return run

    run = load()
    assert (run.batch_size, run.images_per_prompt, run.seed, run.overwrite_existing) == (1, 1, 0, True)
    assert (run.output_format, run.dataset_limit, run.eval_random_sample, run.dataset_dir) == ("png", -1, False, None)
    assert run.output_dir == str(Path.cwd() / "outputs")

    # Relative directories are resolved against the directory img_eval starts in, when the file is loaded.
    run = load("  output_dir: shared", "  dataset_dir: shared/datasets")
    assert run.output_dir == str(Path.cwd() / "shared")
    assert run.dataset_dir == str(Path.cwd() / "shared" / "datasets")


def test_launch_file_in_runs_takes_evaluator_configs_from_its_own_eval_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launch file located in runs/ resolves evaluator configs from its sibling eval/ directory."""
    monkeypatch.chdir(REPO_ROOT)
    (tmp_path / "runs").mkdir()
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "reward.yaml").write_text(
        "clipscore:\n  inference_backend: accelerate\n  backend_kwargs:\n    batch_size: 3\n", encoding="utf-8"
    )
    launch_path = tmp_path / "runs" / "launch.yaml"
    launch_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: dummy",
                "  model_path: none",
                "evaluation:",
                "  benchmark: drawbench",
                "  evaluator_config:",
                "    reward_model_config: {backend: clipscore, config_path: reward.yaml}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (run,) = load_launch_config(launch_path).runs
    assert run.reward_model is not None
    assert run.reward_model.backend_kwargs == {"batch_size": 3}


def test_judge_benchmarks_that_score_one_image_reject_several_judged_images(tmp_path: Path) -> None:
    """Single-image judge benchmarks reject configurations that specify multiple judged images per prompt."""
    judge = ["    mllm_as_judge_config:", "      config_path: judge_shared.yaml"]
    reward = ["    reward_model_config:", "      backend: clipscore", "      config_path: reward.yaml"]

    def load(evaluator: list[str], random_sample: bool) -> RunConfig:
        launch = tmp_path / "configs" / "runs" / "launch.yaml"
        launch.parent.mkdir(parents=True, exist_ok=True)
        launch.write_text(
            "\n".join(
                [
                    "generation:",
                    "  model_name: dummy",
                    "  model_path: none",
                    "  images_per_prompt: 2",
                    "evaluation:",
                    "  benchmark: gedit",
                    f"  eval_random_sample: {str(random_sample).lower()}",
                    "  evaluator_config:",
                    *evaluator,
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        return load_launch_config(launch, config_root=CONFIG_ROOT).runs[0]

    with pytest.raises(ValueError, match=r"'gedit' judges 1 image\(s\) per prompt.*eval_random_sample: true"):
        load(judge, random_sample=False)
    assert load(judge, random_sample=True).images_per_prompt == 2  # one random image per prompt is judged
    assert load(reward, random_sample=False).images_per_prompt == 2  # a reward model scores every image


def test_a_judge_is_rejected_for_a_benchmark_that_only_reward_models_score(tmp_path: Path) -> None:
    """drawbench and geneval have no hooks that turn a judge's replies into scores: a launch file that gives them a
    judge config is rejected when it is loaded, not at the end of evaluation, after every image has been generated
    and judged."""
    judge = ["    mllm_as_judge_config:", "      config_path: judge_shared.yaml"]
    reward = ["    reward_model_config:", "      backend: clipscore", "      config_path: reward.yaml"]

    def load(benchmark: str, evaluator: list[str]) -> list[RunConfig]:
        launch = tmp_path / "configs" / "runs" / "launch.yaml"
        launch.parent.mkdir(parents=True, exist_ok=True)
        launch.write_text(
            "\n".join(
                [
                    "generation:",
                    "  model_name: dummy",
                    "  model_path: none",
                    "evaluation:",
                    f"  benchmark: {benchmark}",
                    "  evaluator_config:",
                    *evaluator,
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        return list(load_launch_config(launch, config_root=CONFIG_ROOT).runs)

    for benchmark in ("drawbench", "geneval", "wise, drawbench"):
        message = rf"Benchmark '{benchmark.split(', ')[-1]}' cannot be scored by an MLLM judge.*reward_model_config"
        with pytest.raises(ValueError, match=message):
            load(benchmark, judge)
    # The reverse does not exist: a reward model scores a benchmark with or without judge hooks.
    assert [run.evaluator for run in load("wise, drawbench", reward)] == ["reward_model", "reward_model"]
    assert [run.evaluator for run in load("wise", judge)] == ["mllm_as_judge"]


def test_dreamsim_rejects_runs_that_give_it_one_image_per_prompt(tmp_path: Path) -> None:
    """DreamSim evaluates diversity among multiple images per prompt and rejects single-image configurations."""
    pytest.importorskip("dreamsim")  # a base dependency, but not in requirements-ci.txt

    def load(images_per_prompt: int, random_sample: bool) -> RunConfig:
        launch = tmp_path / "configs" / "runs" / "launch.yaml"
        launch.parent.mkdir(parents=True, exist_ok=True)
        launch.write_text(
            "\n".join(
                [
                    "generation:",
                    "  model_name: dummy",
                    "  model_path: none",
                    f"  images_per_prompt: {images_per_prompt}",
                    "evaluation:",
                    "  benchmark: drawbench",
                    f"  eval_random_sample: {str(random_sample).lower()}",
                    "  evaluator_config:",
                    "    reward_model_config:",
                    "      backend: dreamsim",
                    "      config_path: reward.yaml",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        return load_launch_config(launch, config_root=CONFIG_ROOT).runs[0]

    with pytest.raises(ValueError, match=r"'dreamsim' compares the images .* set evaluation\.eval_random_sample: f"):
        load(images_per_prompt=4, random_sample=True)
    with pytest.raises(ValueError, match=r"set generation\.images_per_prompt >= 2 \(got 1\)\.$"):
        load(images_per_prompt=1, random_sample=False)
    assert load(images_per_prompt=4, random_sample=False).images_per_prompt == 4


def test_cli_launch_benchmark_args_override_defaults_key_by_key(tmp_path: Path) -> None:
    """A launch file's benchmark_args change only the keys they set (a judge's max_tokens default survives
    `categories: [culture]`), on top of each benchmark's own defaults, for every listed benchmark."""
    config_root = tmp_path / "configs"
    (config_root / "runs").mkdir(parents=True)
    launch_path = config_root / "runs" / "args.yaml"
    launch_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: dummy",
                "  model_path: none",
                "general:",
                "  skip_evaluation: true",
                "evaluation:",
                "  benchmark: wise, t2icompbench",
                "  benchmark_args:",
                "    categories: [culture]",
                "    temperature: 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    runs = {run.benchmark: run.benchmark_args for run in load_launch_config(launch_path).runs}

    for benchmark in ("wise", "t2icompbench"):
        defaults = get_benchmark_defaults(benchmark)["benchmark_args"]
        assert "max_tokens" in defaults
        assert runs[benchmark] == {**defaults, "categories": ["culture"], "temperature": 0.0}


def test_cli_generation_overwrite_existing_defaults_true(tmp_path: Path) -> None:
    config_path = tmp_path / "overwrite_default.yaml"
    config_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "evaluation:",
                "  benchmark: wise",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                "      config_path: judge_shared.yaml",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    launch_cfg = load_launch_config(config_path, config_root=CONFIG_ROOT)
    assert launch_cfg.runs[0].overwrite_existing is True


def test_longcat_model_config_loads_with_expected_defaults() -> None:
    config_path = CONFIG_ROOT / "models" / "longcat_image.yaml"

    launch_cfg = PipelineRunFileConfig.model_validate(load_yaml(config_path))
    generation_cfg = launch_cfg.generation

    assert config_path.is_file()
    assert generation_cfg.model_name == "longcat_image"
    assert generation_cfg.model_path == "meituan-longcat/LongCat-Image"
    assert generation_cfg.model_extra["dtype"] == "bfloat16"
    assert generation_cfg.model_extra["num_inference_steps"] == 50
    assert generation_cfg.model_extra["guidance_scale"] == 4.0
    assert generation_cfg.model_extra["diffusers_kwargs"] == {
        "enable_cfg_renorm": True,
        "enable_prompt_rewrite": True,
    }


def test_longcat_model_config_composes_diffusers_kwargs_via_launch_loader(tmp_path: Path) -> None:
    config_path = tmp_path / "longcat_launch.yaml"
    config_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: longcat_image",
                "  model_path: meituan-longcat/LongCat-Image",
                "  dtype: bfloat16",
                "  num_inference_steps: 50",
                "  guidance_scale: 4.0",
                "  diffusers_kwargs:",
                "    enable_cfg_renorm: true",
                "    enable_prompt_rewrite: true",
                "evaluation:",
                "  benchmark: wise",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                "      config_path: judge_shared.yaml",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    launch_cfg = load_launch_config(config_path, config_root=CONFIG_ROOT)
    run = launch_cfg.runs[0]

    assert run.model_name == "longcat_image"
    assert run.model_path == "meituan-longcat/LongCat-Image"
    assert run.adapter_kwargs["diffusers_kwargs"] == {
        "enable_cfg_renorm": True,
        "enable_prompt_rewrite": True,
    }


def test_cli_general_skip_evaluation_defaults_false_and_parses_true(tmp_path: Path) -> None:
    default_path = tmp_path / "skip_eval_default.yaml"
    default_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "evaluation:",
                "  benchmark: wise",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                "      config_path: judge_shared.yaml",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert load_launch_config(default_path, config_root=CONFIG_ROOT).skip_evaluation is False

    true_path = tmp_path / "skip_eval_true.yaml"
    true_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "general:",
                "  skip_evaluation: true",
                "evaluation:",
                "  benchmark: wise",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert load_launch_config(true_path, config_root=CONFIG_ROOT).skip_evaluation is True


def _plan_launch(
    tmp_path: Path, *, num_gpu: int, skip_evaluation: bool, evaluator: list[str] | None = None
) -> LaunchConfig:
    config_path = tmp_path / "plan.yaml"
    config_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "general:",
                f"  output_dir: {tmp_path / 'outputs'}",
                f"  skip_evaluation: {'true' if skip_evaluation else 'false'}",
                f"  num_gpu: {num_gpu}",
                "evaluation:",
                "  benchmark: wise, dpgbench",
                *(["  evaluator_config:", *evaluator] if evaluator else []),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return load_launch_config(config_path, config_root=CONFIG_ROOT)


JUDGE = ["    mllm_as_judge_config:", "      config_path: judge_shared.yaml"]
REWARD = ["    reward_model_config:", "      backend: clipscore", "      config_path: reward.yaml"]


def _steps(launch) -> list[tuple[str, list[str], bool]]:
    return [(step.phase, [run.benchmark for run in step.runs], step.accelerate) for step in launch]


def test_plan_single_gpu_runs_each_phase_in_process_for_all_benchmarks(tmp_path: Path) -> None:
    launch = _plan_launch(tmp_path, num_gpu=1, skip_evaluation=False, evaluator=JUDGE)
    assert _steps(cli_module.plan_steps(launch, {})) == [
        ("generation", ["wise", "dpgbench"], False),
        ("evaluation", ["wise", "dpgbench"], False),
    ]
    skip = _plan_launch(tmp_path, num_gpu=1, skip_evaluation=True)
    assert _steps(cli_module.plan_steps(skip, {})) == [("generation", ["wise", "dpgbench"], False)]


def test_plan_multi_gpu_launches_accelerate_only_for_benchmarks_with_pending_images(tmp_path: Path) -> None:
    launch = _plan_launch(tmp_path, num_gpu=2, skip_evaluation=False, evaluator=JUDGE)
    assert _steps(cli_module.plan_steps(launch, {"wise": 0, "dpgbench": 3})) == [
        ("generation", ["dpgbench"], True),
        ("evaluation", ["wise", "dpgbench"], False),
    ]
    assert _steps(cli_module.plan_steps(launch, {"wise": 0, "dpgbench": 0})) == [
        ("evaluation", ["wise", "dpgbench"], False),
    ]


def test_plan_multi_gpu_reward_model_evaluates_with_accelerate(tmp_path: Path) -> None:
    launch = _plan_launch(tmp_path, num_gpu=2, skip_evaluation=False, evaluator=REWARD)
    assert _steps(cli_module.plan_steps(launch, {"wise": 1, "dpgbench": 1})) == [
        ("generation", ["wise", "dpgbench"], True),
        ("evaluation", ["wise", "dpgbench"], True),
    ]


def test_cli_worker_runs_only_its_phase_and_benchmarks(tmp_path: Path) -> None:
    """The process an Accelerate worker runs (here without Accelerate): one phase, the benchmarks it is given."""
    launch = write_launch(tmp_path, [], images_per_prompt=1)
    run_cli(launch, extra_env={"IMG_EVAL_INTERNAL_PHASE": "generation", "IMG_EVAL_INTERNAL_BENCHMARK": "golden_t2i"})
    runs = tmp_path / "out" / "runs" / "dummy" / "none"
    assert sorted(path.name for path in runs.iterdir()) == ["golden_t2i"]
    assert list((runs / "golden_t2i" / "gen").glob("*.png"))
    assert not list((runs / "golden_t2i").glob("eval*"))


# ---------- Multi-benchmark config tests ----------


def test_parse_benchmark_names_comma_separated() -> None:
    assert parse_benchmark_names("drawbench, sciencet2i") == ["drawbench", "sciencet2i"]
    assert parse_benchmark_names("drawbench") == ["drawbench"]
    assert parse_benchmark_names("  wise , drawbench , sciencet2i  ") == ["wise", "drawbench", "sciencet2i"]


def test_parse_benchmark_names_list() -> None:
    assert parse_benchmark_names(["drawbench", "sciencet2i"]) == ["drawbench", "sciencet2i"]
    assert parse_benchmark_names(["wise"]) == ["wise"]


def test_evaluation_config_accepts_comma_separated_benchmarks() -> None:
    cfg = PipelineRunEvaluationConfig.model_validate({"benchmark": "drawbench, sciencet2i"})
    assert cfg.benchmark == ["drawbench", "sciencet2i"]


def test_evaluation_config_accepts_list_benchmarks() -> None:
    cfg = PipelineRunEvaluationConfig.model_validate({"benchmark": ["drawbench", "sciencet2i"]})
    assert cfg.benchmark == ["drawbench", "sciencet2i"]


def test_evaluation_config_single_benchmark_stays_string() -> None:
    cfg = PipelineRunEvaluationConfig.model_validate({"benchmark": "wise"})
    assert cfg.benchmark == "wise"


def test_evaluation_config_single_item_list_becomes_string() -> None:
    cfg = PipelineRunEvaluationConfig.model_validate({"benchmark": ["wise"]})
    assert cfg.benchmark == "wise"


def test_multi_benchmark_launch_config_keeps_the_listed_order(tmp_path: Path) -> None:
    config_path = tmp_path / "multi.yaml"
    config_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "evaluation:",
                "  benchmark: wise, dpgbench",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                "      config_path: judge_shared.yaml",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    launch_cfg = load_launch_config(config_path, config_root=CONFIG_ROOT)
    assert [run.benchmark for run in launch_cfg.runs] == ["wise", "dpgbench"]


def test_multi_benchmark_launch_config_selects_run_by_name(tmp_path: Path) -> None:
    config_path = tmp_path / "multi_override.yaml"
    config_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "evaluation:",
                "  benchmark: wise, dpgbench",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                "      config_path: judge_shared.yaml",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    launch_cfg = load_launch_config(config_path, config_root=CONFIG_ROOT)
    assert launch_cfg.run("dpgbench").benchmark == "dpgbench"
    with pytest.raises(ValueError, match="not listed"):
        launch_cfg.run("geneval")


def test_multi_benchmark_yaml_list_format(tmp_path: Path) -> None:
    config_path = tmp_path / "multi_list.yaml"
    config_path.write_text(
        "\n".join(
            [
                "generation:",
                "  model_name: flux",
                "  model_path: black-forest-labs/FLUX.2-klein-4B",
                "evaluation:",
                "  benchmark:",
                "    - sciencet2i",
                "    - dpgbench",
                "  evaluator_config:",
                "    mllm_as_judge_config:",
                "      config_path: judge_shared.yaml",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    launch_cfg = load_launch_config(config_path, config_root=CONFIG_ROOT)
    assert [run.benchmark for run in launch_cfg.runs] == ["sciencet2i", "dpgbench"]
