"""Backward-compatible wrapper for the training CLI."""
from __future__ import annotations

from predictive_maintenance.train import main


if __name__ == "__main__":
    raise SystemExit(main())
