"""Run DI, IFA-ReAct, or Datawise on identical official InfiAgent tasks.

Launch using EACH baseline's own Python interpreter (required packages differ).
This module reads no Gold, never downloads data, and writes every requested ID,
including failed tasks, as a new immutable experiment run.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from experiments.benchmarks.download import DATA_ROOT, PROJECT_ROOT as ROOT
from experiments.benchmarks.load_datasets import InfiAgentBenchmark
REPRO = {
    "di": ROOT / "experiments/baselines/external/di/DataInterpreter-DABench-Reproduction/MetaGPT-DABench-2024",
    "ifa": ROOT / "experiments/baselines/external/ifa/InfiAgent-DABench-Reproduction",
    "datawise": ROOT / "experiments/baselines/external/datawise/DatawiseAgent-Reproduction/DatawiseAgent",
}
for _name, _variable in {"di": "DI_ROOT", "datawise": "DATAWISE_ROOT", "ifa": "IFA_ROOT"}.items():
    if os.getenv(_variable):
        REPRO[_name] = Path(os.environ[_variable]).expanduser().resolve()
TAG_PATTERN = re.compile(r"@([A-Za-z_][A-Za-z_0-9]*)\[([^\]\r\n]*)\]")


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def select_tasks(data_root: Path, ids: list[str]) -> list[dict]:
    benchmark = InfiAgentBenchmark({"data_root": data_root})
    by_id = {task.task_id: task for task in benchmark.load_tasks("dev")}
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs in selection")
    unknown = sorted(set(ids) - by_id.keys())
    if unknown:
        raise ValueError(f"Unknown InfiAgent IDs: {unknown}")
    return [{"id": ident,
             "public_task": {"instruction": by_id[ident].instruction,
                             "output": list(by_id[ident].output.names)},
             "csv_path": (ROOT / by_id[ident].inputs[0].uri).resolve()} for ident in ids]



def normalize_agent_response(value) -> str:
    """Read final text content from structured baseline responses, never repr.

    MetaGPT can return Message.content and notebook/chat APIs can return
    response_content. Converting the whole object to str() can pick up tool
    logs or previous answers as spurious final labels.
    """
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    for key in ("response_content", "final_answer", "answer", "content", "output"):
        if isinstance(value, dict) and key in value and value[key] is not None:
            return normalize_agent_response(value[key])
    if isinstance(value, dict) and isinstance(value.get("messages"), list):
        for message in reversed(value["messages"]):
            role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
            if role in ("assistant", "ai"):
                return normalize_agent_response(message)
        raise ValueError("No assistant final message in response messages")
    if isinstance(value, (list, tuple)):
        chunks = []
        for item in value:
            if isinstance(item, dict) and item.get("type") not in ("text", "output_text", None):
                continue
            content = normalize_agent_response(item)
            if content:
                chunks.append(content)
        return "\n".join(chunks)
    for key in ("response_content", "final_answer", "answer", "content"):
        if hasattr(value, key):
            content = getattr(value, key)
            if content is not None:
                return normalize_agent_response(content)
    raise TypeError(
        "Unsupported baseline response type: " + type(value).__name__ +
        "; inspect the raw provider API instead of converting its repr into an answer"
    )


def extract_di_execution_outputs(actor, response) -> str:
    """Use MetaGPT's executed Task.result, not its plan/context Message.

    The vendored DI Role._plan_and_act returns get_useful_memories()[0],
    which is a context Message containing the original requirement and
    unexecuted plan text. Parsing that Message may treat answer format
    examples from the user prompt as calculated results.
    """
    planner = getattr(actor, "planner", None)
    plan = getattr(planner, "plan", None)
    tasks = getattr(plan, "tasks", None)
    if tasks:
        actual = [
            normalize_agent_response(getattr(task, "result"))
            for task in tasks
            if getattr(task, "is_success", False) and getattr(task, "result", None)
        ]
        if not actual:
            raise RuntimeError("DI plan completed without successful task execution output")
        return "\n".join(actual)
    # Non-planning DI variants may return a proper answer message directly.
    return normalize_agent_response(response)


FINAL_MARKER = re.compile(
    r"^\s*(?:final(?:\s+answer)?|最终答案|答案)\s*[:：]\s*",
    flags=re.IGNORECASE | re.MULTILINE,
)


def extract_final_tags(text: str, expected: list[str]) -> tuple[str, list[str]]:
    """Keep all required tag names; never use model reasoning trace or Gold to repair values."""
    # Only take tags after the LAST explicit final-answer heading, if present.
    # Without a heading, retain existing tag behavior for legacy providers.
    text = text or ""
    final_markers = list(FINAL_MARKER.finditer(text))
    if final_markers:
        text = text[final_markers[-1].end():]
    hits = TAG_PATTERN.findall(text)
    latest = {key: value for key, value in hits if key in expected}
    missing = [key for key in expected if key not in latest]
    formatted = "\n".join(f"@{key}[{latest[key]}]" for key in expected if key in latest)
    return formatted, missing


def adapter(method: str, *, async_di=False):
    if method == "di":
        sys.path.insert(0, str(REPRO["di"]))
        # Match the original DI reproduction working directory. CWD is set
        # exactly once, before starting worker threads.
        di_root = REPRO["di"] / "examples/di/InfiAgent-DABench"
        os.chdir(di_root)
        # Verify the actual local MetaGPT model configuration before run.
        # API credentials are never logged or included in a snapshot.
        expected = os.getenv("LLM_MODEL")
        active = REPRO["di"] / "config/config2.yaml"
        if expected and active.exists():
            import yaml
            configured = (yaml.safe_load(active.read_text(encoding="utf-8")) or {}).get("llm", {}).get("model")
            if configured and str(configured) != expected:
                raise RuntimeError(
                    f"DI config2.yaml model={configured!r}, but LLM_MODEL={expected!r}. "
                    "Align before running a fair comparison."
                )
        from metagpt.roles.di.data_interpreter import DataInterpreter
        async def invoke(row: dict) -> str:
            # Fresh agent for EVERY task; no shared Notebook agent state.
            actor = DataInterpreter()
            path = str(row["csv_path"])
            prompt = row["public_task"]["instruction"] + (
                "\n\n本题 CSV 的绝对路径（已提供到本地工作目录，不需下载）：\n" + path
            )
            result = await actor.run(prompt)
            return extract_di_execution_outputs(actor, result)
        return invoke if async_di else lambda row: asyncio.run(invoke(row))

    if method == "ifa":
        sys.path.insert(0, str(REPRO["ifa"] / "InfiAgent/pipeline/src"))
        sys.path.insert(0, str(REPRO["ifa"] / "reproduction_tools"))
        sys.path.insert(0, str(REPRO["ifa"]))
        # Match the upstream import-time relative path behavior.
        os.chdir(REPRO["ifa"] / "InfiAgent/pipeline")
        from infiagent.services.chat_complete_service import predict
        from io import BytesIO
        config = REPRO["ifa"] / "reproduction_configs/react_agent_openai_compatible_qwen.yaml"
        if not config.is_file():
            raise FileNotFoundError(config)
        model = os.getenv("INFIAGENT_MODEL") or os.getenv("LLM_MODEL")
        if not model:
            raise RuntimeError("Set INFIAGENT_MODEL/LLM_MODEL explicitly to match the experiment base model")
        # The actual ChatOpenAI provider ignores model_name passed to predict();
        # it instead reads reproduction_configs/model.yaml.
        active_model_cfg = REPRO["ifa"] / "reproduction_configs/model.yaml"
        if not active_model_cfg.is_file():
            raise FileNotFoundError("IFA provider config absent: " + str(active_model_cfg))
        import yaml
        effective_model = (yaml.safe_load(active_model_cfg.read_text(encoding="utf-8-sig")) or {}).get("llm", {}).get("model")
        if effective_model != model:
            raise RuntimeError(
                f"IFA ChatOpenAI uses model.yaml model={effective_model!r}, "
                f"but requested={model!r}. Update local model.yaml before fair testing."
            )
        class UploadedFile:
            def __init__(self, path: Path):
                self.name = path.name
                self.type = "text/csv"
                self._buffer = BytesIO(path.read_bytes())
                self.size = len(self._buffer.getbuffer())
            def read(self, n=-1): return self._buffer.read(n)
            def seek(self, offset, whence=0): return self._buffer.seek(offset, whence)
            def tell(self): return self._buffer.tell()
            def getvalue(self): return self._buffer.getvalue()
            def getbuffer(self): return self._buffer.getbuffer()
        # Official config resolves relative sandbox configuration from pipeline/.
        async def invoke(row):
            out = await predict(
                prompt=row["public_task"]["instruction"],
                model_name=model,
                uploaded_files=[UploadedFile(row["csv_path"])],
                config_path=str(config),
            )
            return normalize_agent_response(out)
        return invoke if async_di else lambda row: asyncio.run(invoke(row))

    if method == "datawise":
        sys.path.insert(0, str(REPRO["datawise"] / "evaluation"))
        chat_client = importlib.import_module("chat_test_asyncio")
        # Datawise backend and Docker must be started INDEPENDENTLY beforehand.
        # Check the ACTUAL running server, not a possibly stale default_config.yaml.
        import httpx
        endpoint = chat_client.BASE_URL.rstrip("/") + "/experiment_config"
        response = httpx.get(endpoint, timeout=15)
        response.raise_for_status()
        effective = response.json()
        expected = os.getenv("LLM_MODEL")
        if not isinstance(effective, dict) or effective.get("method") != "datawise":
            raise RuntimeError("Unexpected Datawise backend identity")
        if not expected or effective.get("llm_model") != expected:
            raise RuntimeError(
                f"Datawise running model={effective.get('llm_model')!r}, "
                f"expected LLM_MODEL={expected!r}. Restart server with a matching CUSTOM_CONFIG."
            )
        if not effective.get("docker_executor"):
            raise RuntimeError("Datawise server is not using Docker execution as requested")
        temperature = effective.get("temperature")
        if temperature is None or abs(float(temperature)) > 1e-8:
            raise RuntimeError(
                f"Datawise server temperature={temperature!r}; use temperature=0.0 for this controlled comparison."
            )
        user_id = str(chat_client.create_user(
            username="flowagent-infiagent-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        ))
        def invoke(row):
            ident = row["id"]
            session_id = str(chat_client.create_session(
                user_id=user_id, session_name=str(ident)))
            chat_client.upload_file(user_id, session_id, file_path=str(row["csv_path"]))
            response = chat_client.chat(
                user_id, session_id,
                query=row["public_task"]["instruction"] +
                      "\n\nCSV 文件 " + row["csv_path"].name + " 已上传。请直接使用它，不要联网。",
            )
            if not isinstance(response, dict) or not response.get("response_content"):
                raise RuntimeError("Datawise session returned no response_content")
            return normalize_agent_response(response["response_content"])
        return invoke

    raise ValueError("Unsupported external baseline: " + method)


def run(method: str, run_id: str, task_ids: list[str], data_root=ROOT / DATA_ROOT,
        runs_root=ROOT / "results/runs", parallel=1) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("Invalid run-id")
    if not 1 <= parallel <= 10:
        raise ValueError("parallel must be 1..10")
    # Verify all public assets before making any model call or writing run output.
    tasks = select_tasks(Path(data_root), task_ids)
    fn = adapter(method)
    out = Path(runs_root).resolve() / run_id
    if out.exists():
        raise FileExistsError(f"Run already exists; choose a new ID: {out}")
    out.mkdir(parents=True)
    (out / "details").mkdir()
    (out / "selection.json").write_text(json.dumps(task_ids, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = {"run_id": run_id, "method": method, "benchmark": "infiagent",
                "split": "dev", "parallel": parallel, "task_ids": task_ids,
                "data_root": str(Path(data_root).resolve()),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "llm_model_requested": os.getenv("LLM_MODEL"),
                "infiagent_model_requested": os.getenv("INFIAGENT_MODEL"),
                "note": "Datawise backend model is configured server-side; verify separately."}
    (out / "run_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    log = out / (run_id + ".log")
    predictions_path = out / "predictions.jsonl"

    def one(row):
        start = time.perf_counter()
        task = row["public_task"]
        names = list(task["output"]) if isinstance(task["output"], list) else []
        raw = ""; status = "error"; error = None
        try:
            raw = fn(row)
            if not isinstance(raw, str) or not raw.strip():
                raise RuntimeError("Model returned an empty response")
            if re.search(r"(?i)\b(llm\s*fail|api\s*error|request\s*failed)\b", raw[:250]):
                raise RuntimeError("Model returned an API/LLM failure notification")
            answer, missing = extract_final_tags(raw, names)
            status = "success" if not missing and answer else "format_error"
            if missing:
                error = "Missing tagged answers: " + ", ".join(missing)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:600]}"
            answer = ""
        return {
            "benchmark": "infiagent", "task_id": row["id"], "method": method,
            "status": status, "answer": answer,
            "error": error, "latency_seconds": round(time.perf_counter()-start, 3),
            "raw_response": raw,
            "csv_sha256": hashlib.sha256(row["csv_path"].read_bytes()).hexdigest(),
        }

    # Writer runs on the primary thread: no partial/overlapping JSONL lines.
    with log.open("x", encoding="utf-8") as logs, predictions_path.open("x", encoding="utf-8") as out_file:
        logs.write(f"run_id={run_id} method={method} tasks={len(tasks)} parallel={parallel}\n")
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = {pool.submit(one, row): row for row in tasks}
            for future in as_completed(futures):
                row = futures[future]
                result = future.result()
                raw = result.pop("raw_response")
                # Raw transcript is local-only; never include raw prompt in run-level log.
                (out / "details" / (row["id"] + ".json")).write_text(
                    json.dumps({**result, "raw_response": raw}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                out_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_file.flush()
                logs.write(
                    f"id={row['id']} status={result['status']} time={result['latency_seconds']} "
                    f"response={str(result['answer'])[:360]!r} error={str(result['error'])[:200]!r}\n"
                )
                logs.flush()
    # Completion invariant: even failures must have exactly one prediction row.
    results = read_jsonl(predictions_path)
    if len(results) != len(tasks) or {x["task_id"] for x in results} != set(task_ids):
        raise RuntimeError("Run completeness invariant failed")
    (out / "summary.json").write_text(json.dumps({
        **metadata, "requested": len(tasks),
        "status_counts": {s: sum(r["status"] == s for r in results)
                          for s in sorted({r["status"] for r in results})},
        "status": "complete",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=tuple(REPRO), required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--ids-file", type=Path, required=True,
                   help="JSON array of IDs infiagent-0, ... produced by shared matrix")
    p.add_argument("--data-root", type=Path, default=ROOT / DATA_ROOT)
    p.add_argument("--runs-root", type=Path, default=ROOT / "results/runs")
    p.add_argument("--parallel", type=int, default=1)
    args = p.parse_args(argv)
    ids = json.loads(args.ids_file.read_text(encoding="utf-8"))
    run(args.method, args.run_id, ids, data_root=args.data_root,
        runs_root=args.runs_root, parallel=args.parallel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
