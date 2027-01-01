"""Subprocess adapters: retain upstream agents, share public inputs and scoring."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from dotenv import dotenv_values, load_dotenv

from baselines.base import Method, RunContext
from baselines.direct_code.method import PROJECT_ROOT, public_table_context, stage_inputs
from experiments.runners.schemas import ResultSpec, TaskSpec

def _interpreter(name: str) -> Path:
    key = f"{name.upper()}_PYTHON"
    value = os.getenv(key) or dotenv_values(PROJECT_ROOT / ".env").get(key)
    return Path(value).expanduser() if value else Path()


PYTHONS = {name: _interpreter(name) for name in ("ifa", "di")}


def shared_model_config():
    # Matches FlowAgent's LLMConfig and dotenv precedence. Never persist api_key.
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    from flowagent.schemas.model import LLMConfig
    config = LLMConfig().model_dump()
    if not config.get("api_key"):
        raise RuntimeError("Missing LLM_API_KEY")
    return config


def public_prompt(task, files, summary, method=None):
    return (
        f"Local input files (read these full files for local computation): {json.dumps(files)}\n\n"
        f"{summary}\n\nTask:\n{task.instruction}\n\n"
        f"Output contract:\n{task.output_contract.description}\n\n"
        "The model receives no raw table rows, regardless of table size. "
        "Do not display, print or serialize table rows to the conversation. "
        "Local Python may read full CSV files and compute all required statistics. "
        "Use emit_metric('metric_name', scalar_value) for numeric diagnostics and named final answers; "
        "tables, arrays, arbitrary text and images are summarized before feedback. "
        "Emit every requested final scalar under its exact output name. "
        "The @name[value] format describes answer data, never bare Python syntax. "
        "Inside Python use emit_metric, or print a quoted tagged string; never write a bare @name[value] line. "
        + ("For DI code-generation steps return only executable Python. The adapter formats the final named scalars. " if method == "di" else "Return all final @name[value] tags in the final agent answer. ") +
        "Use only the listed inputs; do not access network or other project files."
    )


class NativeAgentMethod(Method):
    def run(self, task: TaskSpec, context: RunContext) -> ResultSpec:
        if task.benchmark != "infiagent" or task.output_contract.type != "tagged_text":
            raise ValueError("IFA/DI adapters currently support InfiAgent tagged-text tasks")
        started = time.perf_counter()
        workspace = context.task_workspace(task.task_id)
        files = stage_inputs(task.inputs, workspace, use_input_paths=True)
        summary = public_table_context(task)
        schemas = json.loads(summary.splitlines()[-1])
        model = shared_model_config()
        python = Path(self.config.get("python_executable") or PYTHONS[self.name])
        if not python.is_file():
            raise FileNotFoundError(f"Missing {self.name} Python: {python}")
        safe = workspace.name
        evidence = context.details_dir / "native" / safe
        evidence.mkdir(parents=True, exist_ok=False)
        payload = {
            "method": self.name, "task_id": task.task_id, "workspace": str(workspace),
            "evidence_dir": str(evidence.resolve()), "details_dir": str(context.details_dir.resolve()),
            "prompt": public_prompt(task, files, summary, method=self.name), "files": files,
            "columns": sorted({str(c) for schema in schemas.values() for c in schema.get("columns", [])}),
            "answer_names": list(task.output.names),
            "max_model_calls": int(self.config.get("max_model_calls", 30)),
        }
        request = workspace / "request.json"
        response = workspace / "response.json"
        request.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        policy = {"initial_context": "schema_summary_v1_no_rows", "execution_feedback": "typed_scalar_feedback_v1",
                  "summary_sha256": hashlib.sha256(summary.encode("utf-8")).hexdigest(),
                  "model": {k: v for k, v in model.items() if k != "api_key"},
                  "python_executable": str(python), "variant": "upstream agent with shared summary and typed feedback"}
        policy["max_model_calls"] = payload["max_model_calls"]
        (evidence / "protocol.json").write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")
        (evidence / "public_input.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(PROJECT_ROOT),
               "FLOWAGENT_NATIVE_LLM": json.dumps(model)}
        timed_out = False
        with (evidence / "worker.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [str(python), "-X", "utf8", "-m", "baselines.native_agents.worker", str(request), str(response)],
                cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT,
                **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}))
            try:
                process.wait(timeout=float(self.config.get("timeout_seconds", 1800)))
            except subprocess.TimeoutExpired:
                timed_out = True
                # Terminate only this task's process tree, including its notebook kernel.
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   stdout=log, stderr=subprocess.STDOUT, check=False,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
                else:
                    process.kill()
                process.wait()
        if response.exists() and not timed_out:
            output = json.loads(response.read_text(encoding="utf-8"))
        else:
            output = {"status": "timeout" if timed_out else "error", "error":
                      "Native task timed out" if timed_out else f"Native worker exited {process.returncode}; see worker.log"}
        usage = dict(output.get("usage") or {})
        # A timed-out worker may already have paid requests; recover durable counters.
        if not usage:
            calls = context.details_dir / "model_calls" / task.task_id
            requests = list(calls.glob("*.request.json"))
            responses = [json.loads(p.read_text(encoding="utf-8")) for p in calls.glob("*.response.json")]
            usage = {"llm_calls": len(requests), "input_tokens": sum(int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in responses),
                     "output_tokens": sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in responses),
                     "total_tokens": sum(int((r.get("usage") or {}).get("total_tokens") or 0) for r in responses)}
        usage.update(wall_seconds=round(time.perf_counter() - started, 6))
        detail = {"task_id": task.task_id, "method": self.name, "protocol": policy,
                  "result": {"error": output.get("error"), "answer": output.get("answer"),
                             "execution_success": output.get("execution_success", False)},
                  "native": output}
        (context.details_dir / f"{safe}.json").write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
        return ResultSpec(benchmark=task.benchmark, task_id=task.task_id, method=self.name,
                          status=output.get("status", "error"), answer=output.get("answer"),
                          error=output.get("error"), trace={"execution_success": output.get("execution_success", False)}, usage=usage)


class IFAMethod(NativeAgentMethod):
    name = "ifa"


class DIMethod(NativeAgentMethod):
    name = "di"
