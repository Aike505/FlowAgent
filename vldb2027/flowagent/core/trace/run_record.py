"""One task-scoped index into existing model evidence and physical executions."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import time

ACTIVE = ContextVar("flowagent_run", default=None)
PHASE = ContextVar("flowagent_phase", default="execution")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache
def revision():
    try:
        root = Path(__file__).resolve().parents[3]
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL)
        diff = git("diff", "HEAD", "--", "flowagent", "experiments", "configs", "evaluation", "baselines", "benchmarks")
        return {"commit": git("rev-parse", "HEAD").decode().strip(),
                "tracked_diff_sha256": hashlib.sha256(diff).hexdigest() if diff else None}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None}


@contextmanager
def phase(name):
    token = PHASE.set(name)
    try:
        yield
    finally:
        PHASE.reset(token)


@contextmanager
def record(path, task, entry, settings):
    import platform
    from flowagent.utils.logger import TASK_ID
    from flowagent.utils.model_evidence import EVIDENCE_DIR

    path = Path(path)
    run = dict(version=1, python=platform.python_version(), task=task, entry=entry, revision=revision(), settings=settings,
               calls=[], executions=[])
    evidence = EVIDENCE_DIR.set(path.parent)
    task_token = TASK_ID.set(task)
    token = ACTIVE.set(run)
    start = time.perf_counter()
    try:
        yield run
    except BaseException as exc:
        run["exception"] = type(exc).__name__
        raise
    finally:
        ACTIVE.reset(token)
        TASK_ID.reset(task_token)
        EVIDENCE_DIR.reset(evidence)
        run["wall_seconds"] = time.perf_counter() - start
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(run, ensure_ascii=False, default=str, indent=2), encoding="utf8")
        tmp.replace(path)


@contextmanager
def execution(operator, node):
    run = ACTIVE.get()
    if run is None:
        yield
        return
    event = dict(operator=operator, node=node, phase=PHASE.get(), status="started",
                 calls_started=len(run["calls"]))
    run["executions"].append(event)
    start = time.perf_counter()
    try:
        yield
        event["status"] = "completed"
    except BaseException as exc:
        event.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        event["seconds"] = time.perf_counter() - start
