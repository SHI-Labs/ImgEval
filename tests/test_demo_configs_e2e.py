"""The launch configs under configs/models are demos of the same shape: they share their run settings, and a file
that departs from one says why in its header comment."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from img_eval.config import RunConfig, load_launch_config
from tests.golden_support import CONFIG_ROOT, REPO_ROOT


def _header(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines[: next(i for i, line in enumerate(lines) if not line.startswith("#"))])


def _assert_shared(key: str, shared: Any, value_of: Callable[[RunConfig], Any]) -> None:
    unexplained = []
    for path in sorted((REPO_ROOT / "configs" / "models").glob("*.yaml")):
        if path.stem == "template":
            continue
        value = value_of(load_launch_config(path, config_root=CONFIG_ROOT).runs[0])
        if value != shared and key not in _header(path):
            unexplained.append(
                f"{path.name}: {key} is {value!r}, the other demos use {shared!r}; its header does not say why"
            )
    assert not unexplained, "\n".join(unexplained)


def test_demo_configs_use_the_default_seed() -> None:
    _assert_shared("seed", 0, lambda run: run.seed)


def test_demo_configs_do_not_ask_for_judge_response_logs() -> None:
    _assert_shared("log_judge_responses", False, lambda run: run.log_judge_responses)


def test_demo_configs_regenerate_their_images_on_a_rerun() -> None:
    _assert_shared("overwrite_existing", True, lambda run: run.overwrite_existing)


def test_demo_configs_draw_the_first_eight_prompts() -> None:
    _assert_shared("dataset_limit", 8, lambda run: run.dataset_limit)


def test_the_template_lists_every_launch_option() -> None:
    """docs/config.md says that configs/models/template.yaml lists every option: each key of the tables of its
    `generation`, `general` and `evaluation` sections, and each field of the launch schema, appears in the template's
    section of that name, set or commented out."""
    import re

    from img_eval.config import PipelineRunEvaluationConfig, PipelineRunGeneralConfig

    template = (REPO_ROOT / "configs" / "models" / "template.yaml").read_text(encoding="utf-8")
    docs = (REPO_ROOT / "docs" / "config.md").read_text(encoding="utf-8")
    schema = {
        "general": set(PipelineRunGeneralConfig.model_fields),
        "evaluation": set(PipelineRunEvaluationConfig.model_fields),
    }
    missing = []
    for section in ("generation", "general", "evaluation"):
        table = docs[docs.index(f"## `{section}`"):].split("\n## ")[0]
        documented = set(re.findall(r"^\| `([a-z_]+)` \|", table, flags=re.M))
        assert documented, f"docs/config.md has no option table for `{section}`; update this test"
        not_documented = schema.get(section, set()) - documented
        assert not not_documented, f"docs/config.md does not document {section}.{sorted(not_documented)}"
        block = re.split(r"^(?=[a-z_]+:\s*$)", template, flags=re.M)
        (body,) = [part for part in block if part.startswith(f"{section}:")]
        listed = set(re.findall(r"^\s*#?\s*([a-z_]+):", body, flags=re.M))
        missing += [f"{section}.{key}" for key in sorted(documented - listed)]
    assert not missing, f"configs/models/template.yaml does not list {missing}"
