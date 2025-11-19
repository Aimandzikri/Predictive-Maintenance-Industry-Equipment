"""Centralized logging utilities for the predictive maintenance package."""
from __future__ import annotations

import logging
from pathlib import Path

from .paths import LOG_DIR

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DEFAULT_LEVEL = logging.INFO


def get_logger(name: str, *, log_file: str | None = None, level: int = DEFAULT_LEVEL) -> logging.Logger:
    """Return a configured logger that logs to both stdout and ``logs/``.

    Args:
        name: Logical logger name. Typically ``__name__`` from the caller.
        log_file: Optional explicit filename for the log. Defaults to ``{name}.log``.
        level: Logging level to configure on the logger.
    """

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = name.replace(".", "_")
    log_filename = log_file or f"{safe_name}.log"
    file_path = LOG_DIR / log_filename

    file_handler = logging.FileHandler(file_path)
    stream_handler = logging.StreamHandler()

    formatter = logging.Formatter(LOG_FORMAT)
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return logger


__all__ = ["get_logger"]
