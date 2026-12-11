"""README and docs/ describe what ships: every model, benchmark and reward backend has its table row, every adapter
name is documented, and the README counts match. A plugin PR that forgets one of these fails here with the fix.
The README's first install command uses the constraints file. The license files are checked too: LICENSE is the
Apache-2.0 text, and THIRD_PARTY_NOTICES.md has a row for every benchmark with the upstream commit its utils.py
cites and the dataset revision its benchmark.yaml pins."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from tests.golden_support import REPO_ROOT

SRC = REPO_ROOT / "src" / "img_eval"


def _text(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


def _table_rows(doc: str, section: str) -> set[str]:
    text = _text(doc)
    body = text[text.index(section) :]
    return set(re.findall(r"^\| `([A-Za-z0-9_.-]+)` \|", body, flags=re.M))


def _registered(pattern: str, directory: Path) -> set[str]:
    modules = sorted(path for path in directory.glob("*.py") if not path.name.startswith("_"))
    sources = "".join(path.read_text(encoding="utf-8") for path in modules)
    return set(re.findall(pattern + r"""\(\s*["']([^"']+)["']""", sources))


SHIPPED = {
    "models": {path.stem for path in (REPO_ROOT / "configs" / "models").glob("*.yaml")} - {"template"},
    "benchmarks": {
        re.search(r"^benchmark:\s*(\S+)", path.read_text(encoding="utf-8"), flags=re.M).group(1)  # type: ignore[union-attr]
        for path in (SRC / "benchmarks").glob("*/benchmark.yaml")
    },
    "reward backends": _registered("@register_reward_model", SRC / "evaluators" / "rewards") - {"dummy"},
}
TABLES = {
    "models": ("docs/models.md", "## Built-in adapters", "configs/models/<name>.yaml"),
    "benchmarks": ("docs/benchmarks.md", "## Built-in benchmarks", "src/img_eval/benchmarks/<name>/"),
    "reward backends": ("docs/reward-models.md", "## Built-in backends", "src/img_eval/evaluators/rewards/"),
}


def test_docs_tables_list_exactly_what_ships() -> None:
    problems = []
    for kind, (doc, section, source) in TABLES.items():
        rows = _table_rows(doc, section)
        if missing := sorted(SHIPPED[kind] - rows):
            problems.append(f"{doc} '{section}' has no row for {missing} (shipped in {source})")
        if extra := sorted(rows - SHIPPED[kind]):
            problems.append(f"{doc} '{section}' lists {extra}, which do not ship")
    assert not problems, "\n".join(problems)


def _mentions(doc: str, name: str) -> bool:
    return re.search(rf"(`|adapter: |backend: ){re.escape(name)}\b", doc) is not None


def test_every_adapter_and_reward_backend_is_documented() -> None:
    models_doc, rewards_doc = _text("docs/models.md"), _text("docs/reward-models.md")
    undocumented = [
        f"adapter {name!r} (docs/models.md)"
        for name in sorted(_registered("@register_image_model", SRC / "models"))
        if not _mentions(models_doc, name)
    ] + [
        f"reward backend {name!r} (docs/reward-models.md)"
        for name in sorted(_registered("@register_reward_model", SRC / "evaluators" / "rewards"))
        if not _mentions(rewards_doc, name)
    ]
    assert not undocumented, f"registered but never mentioned: {undocumented}"


def test_readme_counts_match_what_ships() -> None:
    readme = _text("README.md")
    counts = {kind: len(names) for kind, names in SHIPPED.items()}
    claims = {
        "models": [r"Models-(\d+)-", r"(\d+) Models</a>", r"\*\*(\d+) models,"],
        "benchmarks": [r"Benchmarks-(\d+)-", r"(\d+) Benchmarks</a>", r"(\d+) benchmarks, and"],
        "reward backends": [r"Reward_Backends-(\d+)-", r"(\d+) Reward Backends</a>", r"(\d+) reward backends\*\*"],
    }
    wrong = []
    for kind, patterns in claims.items():
        for pattern in patterns:
            match = re.search(pattern, readme)
            assert match, f"README.md no longer contains the {kind} count pattern {pattern!r}; update this test"
            if int(match.group(1)) != counts[kind]:
                wrong.append(f"README.md says {match.group(0)!r}; {counts[kind]} {kind} ship")
    assert not wrong, "\n".join(wrong)


def test_readme_installs_the_tested_versions_first() -> None:
    readme = _text("README.md")
    commands = re.findall(r"^python -m pip install .*$", readme[readme.index("## 📦 Installation") :], flags=re.M)
    assert commands and "-e . -c constraints-gpu-py312.txt" in commands[0], (
        f"README.md's first install command is {commands[:1]}; it must install with the constraints file"
    )
    assert (REPO_ROOT / "constraints-gpu-py312.txt").is_file()


# SHA-256 of https://www.apache.org/licenses/LICENSE-2.0.txt (11,358 bytes).
APACHE_2_0_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
LICENSE_FILES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")


def test_license_is_the_apache_2_0_text_and_ships_with_its_notices() -> None:
    digest = hashlib.sha256((REPO_ROOT / "LICENSE").read_bytes()).hexdigest()
    assert digest == APACHE_2_0_SHA256, "LICENSE is not https://www.apache.org/licenses/LICENSE-2.0.txt byte for byte"

    match = re.search(r"^license-files = \[(.*)\]$", _text("pyproject.toml"), flags=re.M)
    assert match, "pyproject.toml no longer has a one-line license-files list; update this test"
    packaged = set(re.findall(r'"([^"]+)"', match.group(1)))
    assert packaged == set(LICENSE_FILES), f"pyproject.toml license-files is {sorted(packaged)}"
    missing = [name for name in LICENSE_FILES if not (REPO_ROOT / name).is_file()]
    assert not missing, f"license-files that do not exist: {missing}"
    assert "THIRD_PARTY_NOTICES.md" in _text("README.md"), "README.md's license section must point to the notices"


def test_third_party_notices_cover_every_benchmark() -> None:
    notices = _text("THIRD_PARTY_NOTICES.md")
    section = notices[notices.index("## Benchmarks") :].split("\n## ")[0]
    rows = {m.group(1): m.group(0) for m in re.finditer(r"^\| `([A-Za-z0-9_.-]+)` \|.*$", section, flags=re.M)}
    problems = []
    if missing := sorted(SHIPPED["benchmarks"] - set(rows)):
        problems.append(f"THIRD_PARTY_NOTICES.md '## Benchmarks' has no row for {missing}")
    if extra := sorted(set(rows) - SHIPPED["benchmarks"]):
        problems.append(f"THIRD_PARTY_NOTICES.md '## Benchmarks' lists {extra}, which do not ship")
    for name in sorted(SHIPPED["benchmarks"] & set(rows)):
        source = (SRC / "benchmarks" / name / "utils.py").read_text(encoding="utf-8")
        for repository, commit in re.findall(r"github\.com/([\w.-]+/[\w.-]+) @ ([0-9a-f]{7,40})", source):
            if repository not in rows[name] or f"`{commit}`" not in rows[name]:
                problems.append(f"{name}: utils.py cites {repository} @ {commit}; its row in the notices does not")
        config = (SRC / "benchmarks" / name / "benchmark.yaml").read_text(encoding="utf-8")
        dataset = re.search(r"^  path: (\S+)$", config, flags=re.M).group(1)  # type: ignore[union-attr]
        revision = re.search(r"^    revision: ([0-9a-f]{40})\b", config, flags=re.M).group(1)  # type: ignore[union-attr]
        if f"`{dataset}`" not in rows[name] or f"@ `{revision[:7]}`" not in rows[name]:
            problems.append(f"{name}: benchmark.yaml loads {dataset} @ {revision[:7]}; its row in the notices does not")
    assert not problems, "\n".join(problems)
