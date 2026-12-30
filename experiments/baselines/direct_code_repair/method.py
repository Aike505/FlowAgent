from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from experiments.baselines.base import RunContext
from experiments.baselines.direct_code.method import (
    AttemptOutcome,
    DirectCodeMethod,
    _output_requirements,
    _safe_relative_path,
    build_prompt,
    stage_inputs,
    public_table_context,
)
from experiments.runners.schemas import Artifact, ResultSpec, ResultStatus, TaskSpec


def _tail(value: str, limit: int) -> str:
    return value[-max(0, limit) :] if limit else ""


def _error_summary(previous: AttemptOutcome) -> str:
    lines = re.findall(r"^[A-Za-z_.]+(?:Error|Exception):[^\n]*", previous.stderr or "", re.M)
    if lines:
        return lines[-1][:300]
    return str(previous.error or previous.failure_type or "unknown")[:300] if not previous.stderr else str(previous.failure_type)


def _clear_attempt_outputs(task: TaskSpec, workspace: Path) -> None:
    """Remove only output-contract locations inside the fresh task workspace."""

    result_json = workspace / "result.json"
    if result_json.is_file():
        result_json.unlink()
    result_dir = workspace / "result"
    if result_dir.is_dir():
        shutil.rmtree(result_dir)
    for name in task.output_contract.required_artifacts:
        relative = _safe_relative_path(name, field_name="required artifact")
        root_output = workspace / relative
        if root_output.is_file():
            root_output.unlink()


def _build_repair_prompt(
    *,
    task: TaskSpec,
    local_files: list[str],
    previous_code: str,
    previous: AttemptOutcome,
    attempt_index: int,
    stdout_tail_chars: int,
    stderr_tail_chars: int,
    table_context: str = "",
) -> str:
    timeout_message = (
        previous.error if previous.timed_out else "not timed out"
    )
    output_errors = (
        list(previous.output_contract_errors)
        if previous.output_contract_errors
        else []
    )
    return (
        "The previous Python program failed.\n\n"
        f"Task:\n{task.instruction}\n\n"
        f"Available local files:\n{local_files}\n\n"
        f"Public table summary (no raw rows):\n{table_context}\n\n"
        f"Output contract:\n{task.output_contract.description}\n\n"
        f"Required delivery protocol:\n{_output_requirements(task.output_contract)}\n\n"
        f"Previous complete Python program:\n```python\n{previous_code}\n```\n\n"
        "Execution feedback:\n"
        f"- attempt: {attempt_index}\n"
        f"- previous_failure_type: {previous.failure_type}\n"
        f"- exit_code: {previous.exit_code}\n"
        f"- timeout: {timeout_message}\n"
        f"- stderr summary:\n{_error_summary(previous)}\n"
        f"- stdout: omitted under summary-only policy ({len(previous.stdout)} characters); full evidence retained locally\n"
        f"- output contract errors:\n"
        f"{json.dumps(output_errors, ensure_ascii=False)}\n"
        f"- execution error:\n{_error_summary(previous)}\n\n"
        "Generate one corrected, self-contained Python program. Preserve the task intent "
        "and required output format. Inspect the listed local files rather than guessing "
        "their columns or values. Do not use the network. Do not write outside the current "
        "working directory. Return only the complete corrected Python code."
    )


def _attempt_record(outcome: AttemptOutcome, context: RunContext) -> dict[str, Any]:
    return {
        "attempt_index": outcome.attempt_index,
        "attempt_type": outcome.attempt_type,
        "parent_attempt": outcome.parent_attempt,
        "status": outcome.status,
        "exit_code": outcome.exit_code,
        "timed_out": outcome.timed_out,
        "model_seconds": outcome.model_seconds,
        "execution_seconds": outcome.execution_seconds,
        "failure_type": outcome.failure_type,
        "output_contract_errors": list(outcome.output_contract_errors),
        "error": outcome.error,
        "prompt_artifact": outcome.prompt_path.relative_to(context.run_dir).as_posix(),
        "code_artifact": (
            outcome.code_artifact.uri if outcome.code_artifact is not None else None
        ),
        "code_sha256": (
            outcome.code_artifact.sha256 if outcome.code_artifact is not None else None
        ),
        "code_chars": len(outcome.code),
        "code_lines": len(outcome.code.splitlines()) if outcome.code else 0,
        "model_usage": outcome.model_usage,
    }


def _persist_attempt(
    outcome: AttemptOutcome,
    context: RunContext,
    attempt_root: Path,
) -> dict[str, Any]:
    attempt_dir = attempt_root / f"attempt_{outcome.attempt_index}"
    attempt_dir.mkdir(parents=True, exist_ok=False)
    code_name = "generated.py" if outcome.attempt_index == 0 else "repaired.py"
    (attempt_dir / code_name).write_text(
        outcome.code + ("\n" if outcome.code else ""),
        encoding="utf-8",
    )
    (attempt_dir / "stdout.txt").write_text(outcome.stdout, encoding="utf-8")
    (attempt_dir / "stderr.txt").write_text(outcome.stderr, encoding="utf-8")
    record = _attempt_record(outcome, context)
    record.update(
        {
            "attempt_dir": attempt_dir.relative_to(context.run_dir).as_posix(),
            "saved_code": (attempt_dir / code_name)
            .relative_to(context.run_dir)
            .as_posix(),
            "stdout_artifact": (attempt_dir / "stdout.txt")
            .relative_to(context.run_dir)
            .as_posix(),
            "stderr_artifact": (attempt_dir / "stderr.txt")
            .relative_to(context.run_dir)
            .as_posix(),
        }
    )
    (attempt_dir / "attempt.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return record


def _aggregate_usage(
    outcomes: list[AttemptOutcome],
    *,
    wall_seconds: float,
) -> dict[str, Any]:
    totals: dict[str, float] = {}
    for outcome in outcomes:
        for key, value in outcome.model_usage.items():
            if isinstance(value, (int, float)) and (
                key.endswith("_tokens") or key in {"input_tokens", "output_tokens"}
            ):
                totals[key] = totals.get(key, 0) + value
    repair_outcomes = outcomes[1:]
    repair_token_totals: dict[str, float] = {}
    for outcome in repair_outcomes:
        for key, value in outcome.model_usage.items():
            if isinstance(value, (int, float)) and (
                key.endswith("_tokens") or key in {"input_tokens", "output_tokens"}
            ):
                repair_token_totals[key] = repair_token_totals.get(key, 0) + value
    input_tokens = int(totals.get("input_tokens", totals.get("prompt_tokens", 0)) or 0)
    output_tokens = int(
        totals.get("output_tokens", totals.get("completion_tokens", 0)) or 0
    )
    execution_seconds = round(sum(item.execution_seconds for item in outcomes), 6)
    return {
        **totals,
        "model_calls": len(outcomes),
        "llm_calls": len(outcomes),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "embedding_calls": 0,
        "tool_calls": sum(item.exit_code is not None for item in outcomes),
        "repair_calls": len(repair_outcomes),
        "repair_model_calls": len(repair_outcomes),
        "attempt_usage": [item.model_usage for item in outcomes],
        "model_seconds": round(sum(item.model_seconds for item in outcomes), 6),
        "execution_seconds": execution_seconds,
        "execution_stage_seconds": execution_seconds,
        "materialization_seconds": round(
            sum(item.materialization_seconds for item in outcomes), 6
        ),
        "repair_execution_seconds": round(
            sum(item.execution_seconds for item in repair_outcomes),
            6,
        ),
        "repair_tokens": repair_token_totals,
        "regenerated_code_chars": sum(len(item.code) for item in repair_outcomes),
        "regenerated_code_lines": sum(
            len(item.code.splitlines()) for item in repair_outcomes if item.code
        ),
        "wall_seconds": round(wall_seconds, 6),
    }


class DirectCodeRepairMethod(DirectCodeMethod):
    """Execution-feedback repair wrapper around the shared Direct Code attempt path.

    Attempt 0 uses the exact one-shot prompt and shared generation/execution/output
    helpers. Repair prompts contain only public TaskSpec data and local execution
    diagnostics; this method never loads EvalSpec, Gold, or evaluator scores.
    """

    name = "direct_code_repair"

    def run(self, task: TaskSpec, context: RunContext) -> ResultSpec:
        started = time.perf_counter()
        workspace = context.task_workspace(task.task_id)
        safe_id = "".join(
            char if char.isalnum() or char in "-_." else "_" for char in task.task_id
        )
        outcomes: list[AttemptOutcome] = []
        attempt_records: list[dict[str, Any]] = []
        code_artifacts: list[Artifact] = []
        attempt_root = context.artifacts_dir / "attempts" / safe_id

        try:
            if not bool(self.config.get("allow_code_execution", False)):
                raise RuntimeError(
                    "Generated-code execution is disabled; set allow_code_execution=true explicitly"
                )
            local_files = stage_inputs(task.inputs, workspace)
            table_context = public_table_context(task)
            one_shot_prompt = build_prompt(task, local_files, table_context)
            max_repairs = max(
                0,
                int(
                    self.config.get(
                        "max_repairs",
                        self.config.get("max_repair_attempts", 2),
                    )
                ),
            )
            execution_timeout = float(
                self.config.get(
                    "execution_timeout_seconds",
                    self.config.get("timeout_seconds", 120),
                )
            )
            total_timeout_value = self.config.get("total_task_timeout_seconds", 420)
            total_timeout = (
                float(total_timeout_value) if total_timeout_value is not None else None
            )
            stdout_tail_chars = max(0, int(self.config.get("stdout_tail_chars", 4000)))
            stderr_tail_chars = max(0, int(self.config.get("stderr_tail_chars", 8000)))
            repair_on_model_output_error = bool(
                self.config.get("repair_on_model_output_error", True)
            )
            max_model_output_errors = max(
                1,
                int(self.config.get("max_consecutive_model_output_errors", 2)),
            )
            prompt = one_shot_prompt
            consecutive_model_errors = 0
            stop_reason = "max_repairs_exhausted"

            for attempt_index in range(max_repairs + 1):
                elapsed = time.perf_counter() - started
                if total_timeout is not None and elapsed >= total_timeout:
                    stop_reason = "total_task_timeout"
                    break
                if attempt_index > 0:
                    _clear_attempt_outputs(task, workspace)
                remaining = (
                    execution_timeout
                    if total_timeout is None
                    else max(0.001, min(execution_timeout, total_timeout - elapsed))
                )
                outcome = self._run_attempt(
                    task=task,
                    context=context,
                    workspace=workspace,
                    prompt=prompt,
                    prompt_filename=f"{safe_id}.attempt_{attempt_index}.txt",
                    code_filename=f"{safe_id}.attempt_{attempt_index}.py",
                    attempt_index=attempt_index,
                    attempt_type="initial" if attempt_index == 0 else "repair",
                    parent_attempt=attempt_index - 1 if attempt_index else None,
                    timeout_seconds=remaining,
                    artifact_metadata={
                        "attempt_index": attempt_index,
                        "attempt_type": "initial" if attempt_index == 0 else "repair",
                        "parent_attempt": attempt_index - 1 if attempt_index else None,
                    },
                )
                outcomes.append(outcome)
                if outcome.code_artifact is not None:
                    code_artifacts.append(outcome.code_artifact)
                attempt_records.append(_persist_attempt(outcome, context, attempt_root))

                if outcome.succeeded:
                    stop_reason = "output_contract_satisfied"
                    break
                if outcome.failure_type == "model_output_error":
                    consecutive_model_errors += 1
                    if not repair_on_model_output_error:
                        stop_reason = "model_output_repair_disabled"
                        break
                    if consecutive_model_errors >= max_model_output_errors:
                        stop_reason = "consecutive_model_output_errors"
                        break
                else:
                    consecutive_model_errors = 0
                if attempt_index >= max_repairs:
                    stop_reason = "max_repairs_exhausted"
                    break

                prompt = _build_repair_prompt(
                    task=task,
                    local_files=local_files,
                    previous_code=outcome.code,
                    previous=outcome,
                    attempt_index=attempt_index + 1,
                    stdout_tail_chars=stdout_tail_chars,
                    stderr_tail_chars=stderr_tail_chars,
                    table_context=table_context,
                )

            if not outcomes:
                raise TimeoutError("Total task timeout reached before attempt 0")

            final = next((item for item in outcomes if item.succeeded), outcomes[-1])
            first_success = outcomes[0].succeeded
            final_success = final.succeeded
            trace = {
                "stage": self.name,
                "local_files": local_files,
                "attempts": attempt_records,
                "attempt_artifact_root": attempt_root.relative_to(context.run_dir).as_posix(),
                "total_attempts": len(outcomes),
                "repair_count": max(0, len(outcomes) - 1),
                "initial_execution_success": first_success,
                "repair_success": (not first_success) and final_success,
                "final_execution_success": final_success,
                "failure_sequence": [
                    item.failure_type for item in outcomes if item.failure_type
                ],
                "stop_reason": stop_reason,
                **final.trace_fields(),
            }
            usage = _aggregate_usage(
                outcomes,
                wall_seconds=time.perf_counter() - started,
            )
            if final_success:
                return ResultSpec(
                    benchmark=task.benchmark,
                    task_id=task.task_id,
                    method=self.name,
                    status=ResultStatus.SUCCESS.value,
                    answer=final.answer,
                    artifacts=tuple(code_artifacts) + final.result_artifacts,
                    workspace=context.workspace_reference(workspace),
                    trace=trace,
                    usage=usage,
                )
            return ResultSpec(
                benchmark=task.benchmark,
                task_id=task.task_id,
                method=self.name,
                status=final.status,
                artifacts=tuple(code_artifacts),
                workspace=context.workspace_reference(workspace),
                trace=trace,
                usage=usage,
                error=final.error,
            )
        except Exception as exc:  # noqa: BLE001
            return ResultSpec(
                benchmark=task.benchmark,
                task_id=task.task_id,
                method=self.name,
                status=ResultStatus.ERROR.value,
                artifacts=tuple(code_artifacts),
                workspace=context.workspace_reference(workspace),
                trace={
                    "stage": self.name,
                    "attempts": attempt_records,
                    "total_attempts": len(outcomes),
                    "stop_reason": "controller_error",
                },
                usage=_aggregate_usage(
                    outcomes,
                    wall_seconds=time.perf_counter() - started,
                ),
                error=str(exc),
            )
