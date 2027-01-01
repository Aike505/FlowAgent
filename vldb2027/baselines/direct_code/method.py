from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Sequence

from dotenv import load_dotenv

from experiments.runners.schemas import Artifact, DataInput, OutputContract, ResultSpec, ResultStatus, TaskSpec
from baselines.base import Method, RunContext


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def public_table_context(task: TaskSpec) -> str:
    """Same summary producer as FlowAgent; filenames may have no CSV suffix."""
    from flowagent.core.table_summary import read_table_summary, planning_schema, format_summary
    schemas = {}
    for item in task.inputs:
        source = PROJECT_ROOT / item.uri
        if source.suffix.lower() in {".csv", ".xls", ".xlsx"}:
            schemas[item.logical_name] = planning_schema(read_table_summary(item.logical_name, source))
        else:
            schemas[item.logical_name] = {"columns": [], "profile_scope": "non_tabular_file"}
    return format_summary(schemas)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strip_code_fence(text: str) -> str:
    value = text.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        value = "\n".join(lines)
    return value.strip()


class OutputContractError(RuntimeError):
    pass


class UnsupportedOutputContractError(OutputContractError):
    pass


class MissingArtifactsError(OutputContractError):
    def __init__(self, missing: Sequence[str]) -> None:
        self.missing = tuple(missing)
        super().__init__("Required result files were not generated: " + ", ".join(self.missing))


@dataclass
class AttemptOutcome:
    attempt_index: int
    attempt_type: str
    parent_attempt: int | None
    status: str
    prompt_path: Path
    code: str = ""
    code_artifact: Artifact | None = None
    answer: Any | None = None
    result_artifacts: tuple[Artifact, ...] = ()
    exit_code: int | None = None
    timed_out: bool = False
    stdout: str = ""
    stderr: str = ""
    error: str | None = None
    failure_type: str | None = None
    output_contract_errors: tuple[str, ...] = ()
    output_trace: dict[str, Any] = field(default_factory=dict)
    model_seconds: float = 0.0
    execution_seconds: float = 0.0
    materialization_seconds: float = 0.0
    model_usage: dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status == ResultStatus.SUCCESS.value

    def trace_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "execution_success": self.exit_code == 0,
            "complete_task_success": self.succeeded,
        }
        if self.timed_out:
            fields["timeout"] = True
        if self.output_contract_errors:
            fields["output_contract_errors"] = list(self.output_contract_errors)
            missing = [
                item.removeprefix("missing_artifact:")
                for item in self.output_contract_errors
                if item.startswith("missing_artifact:")
            ]
            if missing:
                fields["missing_artifacts"] = missing
        fields.update(self.output_trace)
        return fields


def _safe_relative_path(value: str, *, field_name: str) -> Path:
    normalized = PurePosixPath(value.replace("\\", "/"))
    if (
        not value.strip()
        or normalized.is_absolute()
        or ".." in normalized.parts
        or any(":" in part for part in normalized.parts)
    ):
        raise ValueError(f"Unsafe {field_name}: {value!r}")
    return Path(*normalized.parts)


def stage_inputs(
    inputs: tuple[DataInput, ...],
    workspace: Path,
    *,
    project_root: Path = PROJECT_ROOT,
    use_input_paths: bool = False,
) -> list[str]:
    """Copy only public TaskSpec inputs while preserving their logical paths."""

    local_files: list[str] = []
    destinations: set[Path] = set()
    for item in inputs:
        source = (project_root / item.uri).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Task input not found: {item.uri}")
        if not source.is_relative_to(project_root.resolve()):
            raise ValueError(f"Task input resolves outside the project: {item.uri}")
        if _sha256(source) != item.sha256:
            raise ValueError(f"Task input hash mismatch: {item.uri}")
        relative = _safe_relative_path(item.path if use_input_paths else item.logical_name, field_name="input path")
        destination = workspace / relative
        if relative in destinations or destination.exists():
            raise FileExistsError(f"Duplicate task input destination: {relative.as_posix()}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        destinations.add(relative)
        local_files.append(relative.as_posix())
    return local_files


def _output_requirements(contract: OutputContract) -> str:
    if contract.type == "tagged_text":
        return (
            "Write the final result to ./result.json as a UTF-8 JSON object with exactly "
            'one required field named "answer". The answer value must be a string that '
            "exactly follows the required tagged output format. Do not rely on stdout as "
            "the final answer."
        )
    if contract.type == "text":
        return (
            "Write the final structured text result to ./result.json as a UTF-8 JSON "
            'object with exactly one required field named "answer". The answer must be '
            "JSON-serializable. Do not rely on stdout as the final answer."
        )
    if contract.type == "workspace_files":
        if not contract.required_artifacts:
            raise UnsupportedOutputContractError(
                "workspace_files output contract has no required_artifacts"
            )
        paths = ", ".join(
            f"./result/{_safe_relative_path(name, field_name='required artifact').as_posix()}"
            for name in contract.required_artifacts
        )
        return (
            "Create every required result file under ./result/ using these exact relative "
            f"paths: {paths}. Do not create result.json unless the task itself requires it. "
            "stdout may contain diagnostics only."
        )
    raise UnsupportedOutputContractError(f"Unsupported output contract: {contract.type}")


def build_prompt(task: TaskSpec, local_files: list[str], table_context: str = "") -> str:
    output_requirements = _output_requirements(task.output_contract)
    return (
        "You are a data analyst. Write one self-contained Python script.\n\n"
        f"Local files available in the current working directory:\n{local_files}\n\n"
        f"Public table summary (no raw rows):\n{table_context}\n\n"
        f"Task:\n{task.instruction}\n\n"
        f"Output contract:\n{task.output_contract.description}\n\n"
        f"{output_requirements}\n\n"
        "Inspect the actual local files and column names before analysis. Do not assume "
        "there is only one CSV, and do not invent file paths or column names. Read only "
        "the listed public local inputs. Do not use the network and do not write outside "
        "the current working directory.\n\n"
        "Return only Python code."
    )


def _persist_output(path: Path, workspace: Path, context: RunContext) -> Path:
    """Retain declared outputs before the runner deletes external scratch space."""
    if path.resolve().is_relative_to(context.run_dir.resolve()):
        return path
    destination = context.artifacts_dir / "outputs" / workspace.name / path.relative_to(workspace)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, destination)
    return destination


def collect_required_artifacts(
    workspace: Path,
    contract: OutputContract,
    context: RunContext,
) -> tuple[Artifact, ...]:
    artifacts: list[Artifact] = []
    missing: list[str] = []
    for required_name in contract.required_artifacts:
        relative = _safe_relative_path(required_name, field_name="required artifact")
        candidates = (workspace / "result" / relative, workspace / relative)
        result_path = next((path for path in candidates if path.is_file()), None)
        if result_path is None:
            missing.append(relative.as_posix())
            continue
        result_path = _persist_output(result_path, workspace, context)
        artifacts.append(
            Artifact(
                kind="result_file",
                uri=result_path.relative_to(context.run_dir).as_posix(),
                sha256=_sha256(result_path),
                media_type=mimetypes.guess_type(result_path.name)[0]
                or "application/octet-stream",
                metadata={"required_name": relative.as_posix()},
            )
        )
    if missing:
        raise MissingArtifactsError(missing)
    return tuple(artifacts)


def collect_outputs(
    task: TaskSpec,
    workspace: Path,
    context: RunContext,
) -> tuple[Any | None, tuple[Artifact, ...], dict[str, Any]]:
    if task.output_contract.type in {"tagged_text", "text"}:
        answer = DirectCodeMethod._parse_result(workspace)
        if task.output_contract.type == "tagged_text":
            if not isinstance(answer, str):
                raise OutputContractError("Tagged output answer must be a string")
            expected_tags = set(
                re.findall(r"@(\w+)\[[^\]]+\]", task.output_contract.description)
            )
            actual_tags = set(re.findall(r"@(\w+)\[[^\]]*\]", answer))
            if not actual_tags:
                raise OutputContractError(
                    "Tagged output answer does not contain @name[value]"
                )
            missing_tags = sorted(expected_tags - actual_tags)
            if missing_tags:
                raise OutputContractError(
                    "Tagged output answer is missing required tags: "
                    + ", ".join(missing_tags)
                )
        return (
            answer,
            (),
            {
                "result_path": _persist_output(workspace / "result.json", workspace, context)
                .relative_to(context.run_dir)
                .as_posix()
            },
        )
    if task.output_contract.type == "workspace_files":
        artifacts = collect_required_artifacts(workspace, task.output_contract, context)
        return None, artifacts, {"result_files": [item.uri for item in artifacts]}
    raise UnsupportedOutputContractError(
        f"Unsupported output contract: {task.output_contract.type}"
    )


def _child_env() -> dict[str, str]:
    child_env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
        if key in os.environ
    }
    child_env["PYTHONIOENCODING"] = "utf-8"
    return child_env


def _coerce_process_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


class DirectCodeMethod(Method):
    """One-shot code-generation baseline for framework validation.

    Generated code runs in an isolated working directory, but this phase does
    not provide an OS security sandbox. Set `allow_code_execution` explicitly.
    """

    name = "direct_code"

    def _call_model(self, prompt: str) -> tuple[str, dict[str, Any]]:
        injected: Callable[[str], Any] | None = self.config.get("llm_callable")
        if injected is not None:
            response = injected(prompt)
            if isinstance(response, tuple):
                return str(response[0]), dict(response[1])
            return str(response), {}

        from openai import OpenAI

        load_dotenv(PROJECT_ROOT / ".env", override=True)
        from flowagent.schemas.model import LLMConfig
        shared = LLMConfig()
        api_key = os.getenv(self.config.get("api_key_env", "LLM_API_KEY"))
        base_url = os.getenv(self.config.get("base_url_env", "LLM_BASE_URL"))
        model = self.config.get("model") or os.getenv("LLM_MODEL")
        if not api_key or not model:
            raise RuntimeError("DirectCode requires LLM_API_KEY and LLM_MODEL (or method config overrides)")
        client = OpenAI(api_key=api_key, base_url=base_url or None)
        parameters = dict(
            model=model,
            temperature=float(self.config.get("temperature", 0.0)),
            extra_body={"enable_thinking": shared.enable_thinking},
            messages=[{"role": "user", "content": prompt}],
        )
        if self.config.get("max_tokens") is not None:
            parameters["max_tokens"] = int(self.config["max_tokens"])
        response = client.chat.completions.create(**parameters)
        usage = response.usage.model_dump() if response.usage is not None else {}
        return response.choices[0].message.content or "", usage

    @staticmethod
    def _parse_result(workspace: Path) -> Any:
        result_path = workspace / "result.json"
        if not result_path.is_file():
            raise OutputContractError("result.json was not generated")
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OutputContractError(f"result.json is not valid UTF-8 JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise OutputContractError("result.json must contain a JSON object")
        if "answer" not in payload:
            raise OutputContractError('result.json does not contain an "answer" field')
        return payload["answer"]

    def _run_attempt(
        self,
        *,
        task: TaskSpec,
        context: RunContext,
        workspace: Path,
        prompt: str,
        prompt_filename: str,
        code_filename: str,
        attempt_index: int,
        attempt_type: str,
        parent_attempt: int | None,
        timeout_seconds: float,
        artifact_metadata: dict[str, Any] | None = None,
    ) -> AttemptOutcome:
        prompt_path = context.prompts_dir / prompt_filename
        prompt_path.write_text(prompt, encoding="utf-8")
        outcome = AttemptOutcome(
            attempt_index=attempt_index,
            attempt_type=attempt_type,
            parent_attempt=parent_attempt,
            status=ResultStatus.ERROR.value,
            prompt_path=prompt_path,
        )

        model_started = time.perf_counter()
        from flowagent.utils.model_evidence import begin_request, finish_request
        evidence = begin_request(prompt, stage="direct_code_initial" if attempt_index == 0 else "direct_code_repair",
                                 model=self.config.get("model") or os.getenv("LLM_MODEL", "configured_model"),
                                 root=context.details_dir, task_id=task.task_id,
                                 parameters={"temperature": float(self.config.get("temperature", 0.0)),
                                             "max_tokens": self.config.get("max_tokens"),
                                             "enable_thinking": os.getenv("LLM_ENABLE_THINKING", "false")})
        try:
            generated, outcome.model_usage = self._call_model(prompt)
            finish_request(evidence, response=generated, usage=outcome.model_usage)
        except Exception as exc:  # noqa: BLE001
            finish_request(evidence, error={"type": type(exc).__name__, "message": str(exc)})
            outcome.model_seconds = round(time.perf_counter() - model_started, 6)
            outcome.failure_type = "model_output_error"
            outcome.error = f"{type(exc).__name__}: {exc}"
            return outcome
        outcome.model_seconds = round(time.perf_counter() - model_started, 6)

        try:
            code = _strip_code_fence(generated)
            if not code:
                outcome.failure_type = "model_output_error"
                outcome.error = "Model returned empty code"
                return outcome
            outcome.code = code
            code_path = context.code_dir / code_filename
            code_path.write_text(code + "\n", encoding="utf-8")
            outcome.code_artifact = Artifact(
                kind="generated_code",
                uri=code_path.relative_to(context.run_dir).as_posix(),
                sha256=_sha256(code_path),
                media_type="text/x-python",
                metadata=artifact_metadata or {},
            )
        except Exception as exc:  # noqa: BLE001
            outcome.failure_type = "model_output_error"
            outcome.error = f"Generated code could not be persisted: {type(exc).__name__}: {exc}"
            return outcome

        execution_started = time.perf_counter()
        try:
            # Isolated Python ignores PYTHONUTF8. Keep tracebacks readable across locales.
            command = [sys.executable, "-I", "-X", "utf8", str(code_path.resolve())]
            image = os.getenv("FA_DIRECT_SANDBOX_IMAGE")
            if image:
                # Only the generated program and the disposable task workspace
                # enter the container. Never mount credentials or the checkout.
                command = [
                    "docker", "run", "--rm", "--pull=never", "--network", "none",
                    "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                    "--read-only", "--tmpfs", "/tmp:rw,nosuid,size=128m",
                    "--memory", "2g", "--cpus", "1", "--pids-limit", "96",
                    "--mount", f"type=bind,src={code_path.resolve()},dst=/program.py,readonly",
                    "--mount", f"type=bind,src={workspace.resolve()},dst=/work",
                    "-w", "/work", "--entrypoint", "timeout", image,
                    str(max(1, int(timeout_seconds)-2)), "python", "-I", "-X", "utf8", "/program.py",
                ]
            process = subprocess.run(
                command,
                cwd=workspace,
                capture_output=True,
                encoding="utf-8", errors="replace",
                timeout=timeout_seconds,
                env=None if image else _child_env(),
            )
        except subprocess.TimeoutExpired as exc:
            outcome.execution_seconds = round(time.perf_counter() - execution_started, 6)
            outcome.status = ResultStatus.TIMEOUT.value
            outcome.timed_out = True
            outcome.failure_type = "timeout"
            outcome.stdout = _coerce_process_text(exc.stdout)
            outcome.stderr = _coerce_process_text(exc.stderr)
            outcome.error = f"Execution timed out after {exc.timeout} seconds"
            return outcome
        except Exception as exc:  # noqa: BLE001
            outcome.execution_seconds = round(time.perf_counter() - execution_started, 6)
            outcome.failure_type = "runtime_error"
            outcome.error = f"Execution failed: {type(exc).__name__}: {exc}"
            return outcome

        outcome.execution_seconds = round(time.perf_counter() - execution_started, 6)
        outcome.exit_code = process.returncode
        outcome.stdout = process.stdout
        outcome.stderr = process.stderr
        if process.returncode != 0:
            outcome.failure_type = "runtime_error"
            outcome.error = (
                f"Generated code exited with {process.returncode}: "
                f"{process.stderr.strip()[:4000]}"
            )
            return outcome

        materialization_started = time.perf_counter()
        try:
            outcome.answer, outcome.result_artifacts, outcome.output_trace = collect_outputs(
                task,
                workspace,
                context,
            )
        except OutputContractError as exc:
            outcome.failure_type = "output_contract_error"
            if isinstance(exc, MissingArtifactsError):
                outcome.output_contract_errors = tuple(
                    f"missing_artifact:{item}" for item in exc.missing
                )
            else:
                outcome.output_contract_errors = (str(exc),)
            outcome.error = str(exc)
            return outcome
        except Exception as exc:  # noqa: BLE001
            outcome.failure_type = "output_contract_error"
            outcome.output_contract_errors = (f"{type(exc).__name__}: {exc}",)
            outcome.error = f"Output collection failed: {type(exc).__name__}: {exc}"
            return outcome
        finally:
            outcome.materialization_seconds = round(
                time.perf_counter() - materialization_started, 6
            )

        outcome.status = ResultStatus.SUCCESS.value
        return outcome

    def run(self, task: TaskSpec, context: RunContext) -> ResultSpec:
        started = time.perf_counter()
        workspace = context.task_workspace(task.task_id)
        safe_id = "".join(char if char.isalnum() or char in "-_." else "_" for char in task.task_id)
        trace: dict[str, Any] = {"stage": "direct_code"}
        try:
            if not bool(self.config.get("allow_code_execution", False)):
                raise RuntimeError("Generated-code execution is disabled; set allow_code_execution=true explicitly")
            local_files = stage_inputs(task.inputs, workspace)
            trace["local_files"] = local_files
            prompt = build_prompt(task, local_files, public_table_context(task))
            timeout_seconds = float(
                self.config.get(
                    "execution_timeout_seconds",
                    self.config.get("timeout_seconds", 120),
                )
            )
            outcome = self._run_attempt(
                task=task,
                context=context,
                workspace=workspace,
                prompt=prompt,
                prompt_filename=f"{safe_id}.txt",
                code_filename=f"{safe_id}.py",
                attempt_index=0,
                attempt_type="initial",
                parent_attempt=None,
                timeout_seconds=timeout_seconds,
            )
            trace.update(outcome.trace_fields())
            if outcome.failure_type:
                trace["failure_type"] = outcome.failure_type
            code_artifacts = (
                (outcome.code_artifact,) if outcome.code_artifact is not None else ()
            )
            usage = {
                **outcome.model_usage,
                "model_calls": 1,
                "llm_calls": 1,
                "input_tokens": int(
                    outcome.model_usage.get(
                        "input_tokens", outcome.model_usage.get("prompt_tokens", 0)
                    )
                    or 0
                ),
                "output_tokens": int(
                    outcome.model_usage.get(
                        "output_tokens", outcome.model_usage.get("completion_tokens", 0)
                    )
                    or 0
                ),
                "embedding_calls": 0,
                "tool_calls": 1 if outcome.exit_code is not None else 0,
                "repair_calls": 0,
                "model_seconds": outcome.model_seconds,
                "execution_seconds": outcome.execution_seconds,
                "execution_stage_seconds": outcome.execution_seconds,
                "materialization_seconds": outcome.materialization_seconds,
                "wall_seconds": round(time.perf_counter() - started, 6),
            }
            if outcome.succeeded:
                return ResultSpec(
                    benchmark=task.benchmark,
                    task_id=task.task_id,
                    method=self.name,
                    status=ResultStatus.SUCCESS.value,
                    answer=outcome.answer,
                    artifacts=code_artifacts + outcome.result_artifacts,
                    workspace=context.workspace_reference(workspace),
                    trace=trace,
                    usage=usage,
                )
            return ResultSpec(
                benchmark=task.benchmark,
                task_id=task.task_id,
                method=self.name,
                status=outcome.status,
                artifacts=code_artifacts,
                workspace=context.workspace_reference(workspace),
                trace=trace,
                usage=usage,
                error=outcome.error,
            )
        except Exception as exc:  # noqa: BLE001
            return ResultSpec(
                benchmark=task.benchmark,
                task_id=task.task_id,
                method=self.name,
                status=ResultStatus.ERROR.value,
                workspace=context.workspace_reference(workspace),
                trace=trace,
                usage={"model_calls": 0, "wall_seconds": round(time.perf_counter() - started, 6)},
                error=str(exc),
            )
