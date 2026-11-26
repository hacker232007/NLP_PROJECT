"""Centralized structured logging configuration for TruthLens AI FastAPI backend."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from app.config import DATA_DIR


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure console + rotating file logging for TruthLens AI."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log_file = DATA_DIR / "truthlens_backend.log"

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger("truthlens")
    root.setLevel(level)

    if not root.handlers:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        root.addHandler(stream_handler)

        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    root.propagate = False
    return root


logger = setup_logging()
