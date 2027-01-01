from __future__ import annotations

import os
import sys
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from loguru import logger

TASK_ID = ContextVar("flowagent_task_id", default="run")
MODEL_OUTPUT_CAPTURE = ContextVar("flowagent_model_output_capture", default=False)
CONSOLE_LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()


def setup_logger(*, console: bool = True, log_path: Path | None = None,
                 log_stream: Any = None):
    """Configure console logging or a complete, per-run diagnostic file."""
    logger.remove()
    logger.configure(patcher=lambda record: record["extra"].setdefault("task_id", TASK_ID.get()))
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    if console:
        # Resolve stdout at emission time so embedded callers can replace it safely.
        logger.add(lambda message: sys.stdout.write(str(message)),
                   level=CONSOLE_LOG_LEVEL, colorize=True, enqueue=False,
                   format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | "
                          "[task_id={extra[task_id]}] <cyan>{module}:{function}:{line}</cyan> - <level>{message}</level>")
    options = {} if log_stream else {"encoding": "utf-8"}
    if log_stream is not None or log_path is not None:
        logger.add(log_stream if log_stream is not None else log_path, level="DEBUG", enqueue=True,
                   format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
                          "[task_id={extra[task_id]}] {name}:{function}:{line} - {message}",
                   **options)
    return logger


logger = setup_logger()
