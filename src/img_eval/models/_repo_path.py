"""Add vendored repositories to sys.path for repo_path adapters.

Run different repo_path adapters in separate processes to avoid vendored module-name collisions.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def inject_repo_path(adapter_name: str, repo_dir: Path | str) -> None:
    """Prepend `repo_dir` to sys.path; logs a WARNING on first injection."""
    p = str(Path(repo_dir).expanduser().resolve())
    if p in sys.path:
        return
    logger.warning("Injecting %s vendored repo into sys.path: %s", adapter_name, p)
    sys.path.insert(0, p)
