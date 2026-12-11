from __future__ import annotations

import tomllib

from tests.golden_support import REPO_ROOT


def test_imagereward_extra_installs_with_the_base_dependencies() -> None:
    """The extra holds ImageReward's runtime deps, which resolve with base; the image-reward package itself pins
    timm==0.6.13 and transformers 4.27 (no solution with base), so the README installs it with --no-deps."""
    toml = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    extras = toml["project"]["optional-dependencies"]
    assert extras["reward-imagereward"] == ["fairscale==0.4.13", "openai-clip", "setuptools<81"]
    full_deps = " ".join(extras["full"])
    assert "reward-imagereward" not in full_deps and "image-reward" not in full_deps


def test_readme_documents_the_imagereward_install() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    assert 'python -m pip install -e ".[reward-imagereward]"' in readme
    assert "python -m pip install image-reward==1.5 --no-deps" in readme
