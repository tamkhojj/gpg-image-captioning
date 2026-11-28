"""Structured console + file logging setup."""

from __future__ import annotations

import logging
from pathlib import Path


def setup_logging(logs_dir: str = "./outputs/logs", level: int = logging.INFO) -> logging.Logger:
    log_path = Path(logs_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path / "gpg_sgcd.log", encoding="utf-8"),
        ],
        force=True,
    )
    return logging.getLogger("gpg_sgcd")
