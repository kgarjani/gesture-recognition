"""
Structured logging for gesture events.

Writes events as newline-delimited JSON (JSONL) for easy parsing.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

from .config import LoggingConfig
from .events import GestureEvent


def setup_console_logger(name: str = "gesture_app", level: int = logging.INFO) -> logging.Logger:
    """Create a standard console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


class GestureLogger:
    """Writes gesture events to a JSONL log file."""

    def __init__(self, config: LoggingConfig) -> None:
        self._config = config
        self._file = None
        if config.enabled and config.log_events:
            try:
                self._file = open(config.log_file, "a", encoding="utf-8")
            except OSError as e:
                logging.getLogger("gesture_app").warning(
                    f"Could not open log file {config.log_file}: {e}"
                )

    def log_event(self, event: GestureEvent) -> None:
        """Append a gesture event to the log file."""
        if self._file is None:
            return
        try:
            line = json.dumps(event.to_dict(), ensure_ascii=False)
            self._file.write(line + "\n")
            self._file.flush()
        except OSError:
            pass

    def close(self) -> None:
        """Close the log file."""
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None

    def __del__(self) -> None:
        self.close()
