"""I/O helpers for JSON/YAML/JSONL and directory creation."""

from __future__ import annotations

import json
import math
import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import yaml


def ensure_dir(path: str | Path) -> Path:
    """Create a directory path recursively if missing."""
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _write_atomically(path: str | Path, write: Callable[[IO[str]], None]) -> None:
    """Write to a temporary file next to ``path``, then rename it over ``path``: a full disk or a killed process
    leaves the previous file, never a truncated one."""
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved.with_name(f".{resolved.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "x", encoding="utf-8") as fp:
            write(fp)
        os.replace(tmp, resolved)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def first_non_finite(value: Any, where: str = "") -> tuple[str, float] | None:
    """The first float in ``value`` that is NaN or infinite, and where it is (``a.b[2]``; ``""``: ``value`` itself)."""
    if isinstance(value, float):
        return None if math.isfinite(value) else (where, value)
    if isinstance(value, dict):
        items: Any = ((f"{where}.{key}" if where else str(key), item) for key, item in value.items())
    elif isinstance(value, (list, tuple)):
        items = ((f"{where}[{index}]", item) for index, item in enumerate(value))
    else:
        return None
    for item_where, item in items:
        found = first_non_finite(item, item_where)
        if found is not None:
            return found
    return None


def _require_finite(path: str | Path, data: Any) -> None:
    """JSON has no NaN or infinity (``json`` writes them as ``NaN``, which strict parsers reject), and a non-finite
    score would carry into every average computed from it: fail, saying where it is."""
    found = first_non_finite(data)
    if found is not None:
        where, value = found
        raise ValueError(
            f"{path}: {where or 'the value'} is {value}, not a finite number. JSON cannot hold it; a score that "
            "cannot be computed should be None (null)."
        )


def dump_json(path: str | Path, data: Any) -> None:
    """Write a JSON file with UTF-8 encoding (atomically). NaN or infinity anywhere in ``data`` is an error."""
    _require_finite(path, data)
    _write_atomically(path, lambda fp: json.dump(data, fp, ensure_ascii=False, indent=2, allow_nan=False))


def dump_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Write a JSONL file with one JSON record per line (atomically). NaN or infinity in a row is an error."""
    _require_finite(path, rows)

    def write(fp: IO[str]) -> None:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, allow_nan=False))
            fp.write("\n")

    _write_atomically(path, write)


def load_yaml(path: str | Path) -> Any:
    """Load a YAML file. A file that is not valid YAML is a ValueError that names the file and the place."""
    with open(path, encoding="utf-8") as fp:
        try:
            return yaml.safe_load(fp)
        except yaml.MarkedYAMLError as exc:
            mark = exc.problem_mark
            where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark is not None else ""
            raise ValueError(f"{path} is not valid YAML{where}: {exc.problem}") from exc
        except yaml.YAMLError as exc:
            raise ValueError(f"{path} is not valid YAML: {exc}") from exc
