"""Durable exact public prompts/responses, separate from concise log excerpts."""
from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid
from flowagent.core.trace.run_record import ACTIVE

from flowagent.utils.logger import TASK_ID
from flowagent.utils.audit import audit

EVIDENCE_DIR = ContextVar("model_evidence_dir", default=None)


def _event(task_id, event, **fields):
    token = TASK_ID.set(task_id)
    try:
        audit(event, **fields)
    finally:
        TASK_ID.reset(token)


def begin_request(prompt: str, *, stage: str, model: str, root=None, task_id=None, parameters=None):
    root = root or EVIDENCE_DIR.get()
    if root is None:
        return None
    task_id = task_id or TASK_ID.get()
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in task_id)
    folder = Path(root) / "model_calls" / safe
    folder.mkdir(parents=True, exist_ok=True)
    call_id = uuid.uuid4().hex
    payload = {"call_id": call_id, "task_id": task_id, "stage": stage, "model": model,
               "parameters": parameters or {},
               "created_at": datetime.now(timezone.utc).isoformat(),
               "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
               "prompt_chars": len(prompt), "messages": [{"role": "user", "content": prompt}]}
    path = folder / f"{call_id}.request.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    run = ACTIVE.get()
    if run is not None:
        run["calls"].append(dict(call_id=call_id, stage=stage, model=model,
                                 prompt_sha256=payload["prompt_sha256"], chars=len(prompt),
                                 created_at=payload["created_at"],
                                 request=path.relative_to(root).as_posix(), status="pending"))
    _event(task_id, "model_request", call_id=call_id, stage=stage, evidence=str(path),
          prompt_sha256=payload["prompt_sha256"], prompt_chars=len(prompt))
    return path


def finish_request(path, *, response=None, usage=None, error=None):
    if path is None:
        return
    request = json.loads(path.read_text(encoding="utf-8"))
    payload = {"call_id": request["call_id"], "task_id": request["task_id"],
               "finished_at": datetime.now(timezone.utc).isoformat(),
               "status": "request_failed" if error else "completed", "content": response,
               "usage": usage or {}, "error": error,
               "request_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    target = path.with_name(path.name.replace(".request.json", ".response.json"))
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    run = ACTIVE.get()
    if run is not None:
        for call in reversed(run["calls"]):
            if call["call_id"] == request["call_id"]:
                call.update(status=payload["status"], usage=usage or None,
                            seconds=(datetime.fromisoformat(payload["finished_at"]) -
                                     datetime.fromisoformat(request["created_at"])).total_seconds())
                break
    _event(request["task_id"], "model_response", call_id=request["call_id"], status=payload["status"],
          evidence=str(target), response_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
