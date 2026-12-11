from __future__ import annotations

import fnmatch
import tomllib

from tests.golden_support import REPO_ROOT


def test_package_data_patterns_cover_all_benchmark_assets() -> None:
    """Every file under src/img_eval ships in a wheel: its directory is found as a package (a benchmark directory as
    a namespace package), and a file that is not Python matches a package-data pattern."""
    setuptools = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]

    find = setuptools["packages"]["find"]
    assert find["where"] == ["src"] and find["include"] == ["img_eval*"] and find.get("namespaces", True)
    # Patterns under "*" apply to every package, relative to the package's own directory.
    patterns = [str(item) for item in setuptools["package-data"]["*"]]

    package_root = REPO_ROOT / "src" / "img_eval"
    files = [
        path
        for path in package_root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    ]
    # Package discovery skips a directory whose name contains a dot, with everything below it.
    undiscovered = sorted(
        path.relative_to(package_root).as_posix()
        for path in files
        if any("." in part for part in path.relative_to(package_root).parts[:-1])
    )
    assert not undiscovered, f"Files in directories that package discovery skips: {undiscovered}"

    assets = [path for path in files if path.suffix != ".py"]
    assert any(path.name == "benchmark.yaml" for path in assets)
    unmatched = sorted(
        path.relative_to(package_root).as_posix()
        for path in assets
        if not any(fnmatch.fnmatch(path.name, pattern) for pattern in patterns)
    )
    assert not unmatched, f"Unpackaged assets (add a pattern to [tool.setuptools.package-data]): {unmatched}"
