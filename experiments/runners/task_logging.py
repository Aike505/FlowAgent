from __future__ import annotations

import logging
import threading
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

from flowagent.utils.logger import TASK_ID, logger, setup_logger


@contextmanager
def task_scope(task_id: str):
    token = TASK_ID.set(task_id)
    try:
        yield
    finally:
        TASK_ID.reset(token)


class TaskLogRouter:
    """Route concurrent print, stdlib and Loguru output without replacing streams per task."""

    def __init__(self, directory: Path, suffix: str, aggregate_log_path: Path | None = None):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.suffix = suffix
        self.lock = threading.RLock()
        self.handles = {}
        self.pending = {}
        self.encoding = "utf-8"
        self.aggregate = None
        if aggregate_log_path is not None:
            aggregate_log_path.parent.mkdir(parents=True, exist_ok=True)
            self.aggregate = aggregate_log_path.open("a", encoding="utf-8")

    def _emit(self, task_id: str, text: str):
        safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in task_id)
        if task_id not in self.handles:
            self.handles[task_id] = (self.directory / f"{safe_id}{self.suffix}").open(
                "a", encoding="utf-8")
        handle = self.handles[task_id]
        handle.write(f"[task_id={task_id}] {text}")
        handle.flush()
        # Whitelist concise, structured events to the run-level file.
        # Never mirror arbitrary print/Traceback/prompt text into this summary.
        if self.aggregate is not None and any(tag in text for tag in ("[LLM_OUTPUT]", "[RUN_EVENT]", "[AUDIT]")):
            self.aggregate.write(f"[task_id={task_id}] {text}")
            self.aggregate.flush()

    def write(self, text: str):
        key = (TASK_ID.get(), threading.get_ident())
        with self.lock:
            buffered = self.pending.get(key, "") + text
            while "\n" in buffered:
                line, buffered = buffered.split("\n", 1)
                self._emit(key[0], line + "\n")
            self.pending[key] = buffered
        return len(text)

    def loguru_sink(self, message):
        # The task ID was attached at emission time, before Loguru's queue thread.
        with self.lock:
            self._emit(message.record["extra"]["task_id"], str(message))

    def flush(self):
        with self.lock:
            for (task_id, _), text in self.pending.items():
                if text:
                    self._emit(task_id, text + "\n")
            self.pending.clear()

    def isatty(self):
        return False

    def close(self):
        self.flush()
        for handle in self.handles.values():
            handle.close()
        if self.aggregate is not None:
            self.aggregate.close()


@contextmanager
def run_logging(directory: Path, suffix: str = ".log",
                aggregate_log_path: Path | None = None):
    router = TaskLogRouter(directory, suffix, aggregate_log_path=aggregate_log_path)
    root = logging.getLogger()
    original_handlers = root.handlers[:]
    handler = logging.StreamHandler(router)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root.handlers = [handler]
    setup_logger(console=False, log_stream=router.loguru_sink)
    try:
        with redirect_stdout(router), redirect_stderr(router):
            yield
    except BaseException:
        traceback.print_exc(file=router)
        raise
    finally:
        logger.complete()
        root.handlers = original_handlers
        setup_logger()
        router.close()
