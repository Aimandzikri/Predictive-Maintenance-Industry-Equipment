"""Backward-compatible wrapper for the preprocessing CLI."""
from __future__ import annotations

from predictive_maintenance.preprocess import main


if __name__ == "__main__":
    raise SystemExit(main())
