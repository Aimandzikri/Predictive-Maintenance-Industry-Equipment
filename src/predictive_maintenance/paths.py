"""Utility helpers for working with project paths."""
from __future__ import annotations

import os
from pathlib import Path


def _resolve_project_root() -> Path:
    """Attempt to locate the project root directory.

    Preference order:
    1. ``PREDICTIVE_MAINTENANCE_HOME`` environment variable
    2. Walk up the directory tree until a ``pyproject.toml`` or ``.git`` folder is found
    3. Fallback to the package directory's parent
    """

    env_root = os.getenv("PREDICTIVE_MAINTENANCE_HOME")
    if env_root:
        return Path(env_root).expanduser().resolve()

    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent

    # Fall back to the package directory when no markers are detected
    return current.parent


PROJECT_ROOT = _resolve_project_root()
PACKAGE_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "logs"

__all__ = [
    "PROJECT_ROOT",
    "PACKAGE_ROOT",
    "DATA_DIR",
    "PROCESSED_DATA_DIR",
    "MODELS_DIR",
    "LOG_DIR",
]
