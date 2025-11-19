"""Predictive maintenance tooling for NASA CMAPSS turbofan datasets."""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("predictive-maintenance")
except PackageNotFoundError:  # pragma: no cover - local execution without installation
    __version__ = "0.0.0"

__all__ = ["__version__"]
