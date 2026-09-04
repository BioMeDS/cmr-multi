"""Logging setup shared by scripts and library modules."""
from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logging(
    level: int = logging.INFO,
    log_file: Path | None = None,
    name: str | None = None,
) -> logging.Logger:
    """Configure root logging with a console handler and optional file handler.

    Args:
        level: Logging level (e.g. ``logging.INFO``).
        log_file: When provided, also write logs to this file.
        name: Optional logger name; returns the root logger when omitted.

    Returns:
        The configured logger.
    """
    fmt = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    formatter = logging.Formatter(fmt, datefmt=datefmt)

    root = logging.getLogger()
    root.setLevel(level)
    # Avoid duplicate handlers when called more than once.
    root.handlers.clear()

    console = logging.StreamHandler(stream=sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    return logging.getLogger(name) if name else root
