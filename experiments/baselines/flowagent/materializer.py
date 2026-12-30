from __future__ import annotations

import hashlib
import mimetypes
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
import re

import pandas as pd

from experiments.runners.schemas import Artifact


class ArtifactBindingError(RuntimeError):
    """Raised when public deliverables cannot be bound without guessing."""


@dataclass(frozen=True)
class ArtifactBinding:
    required_name: str
    subtask_id: str
    flow_name: str
    run_var: str
    flow_output: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _safe_relative(value: str) -> Path:
    normalized = PurePosixPath(value.replace("\\", "/"))
    if (
        not value.strip()
        or normalized.is_absolute()
        or ".." in normalized.parts
        or any(":" in part for part in normalized.parts)
    ):
        raise ArtifactBindingError(f"Unsafe required artifact path: {value!r}")
    return Path(*normalized.parts)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_artifact_bindings(
    planner_trace: dict[str, Any], required_artifacts: Iterable[str]
) -> tuple[ArtifactBinding, ...]:
    """Bind unconsumed named plan outputs to ordered public deliverables.

    The binding is fixed after planning and before execution.  It uses only the
    public OutputContract and the declared GlobalPlan; it never reads runtime
    contents, Gold, or invokes another model.
    """

    required = tuple(str(value) for value in required_artifacts)
    if not required:
        raise ArtifactBindingError("workspace_files contract declares no artifacts")
    subtasks = planner_trace.get("global_plan", {}).get("subtasks", [])
    compilation = planner_trace.get("main_compilation", {})
    if not isinstance(subtasks, (list, tuple)) or not subtasks:
        raise ArtifactBindingError("Planner trace has no declared GlobalPlan subtasks")
    subtask_to_flow = dict(compilation.get("subtask_to_flow", {}))
    subtask_to_run = dict(compilation.get("subtask_to_run", {}))
    consumed = {
        str(reference)
        for subtask in subtasks
        for reference in dict(subtask.get("inputs", {})).values()
        if isinstance(reference, str) and not reference.startswith("contract.")
    }
    candidates: list[tuple[str, str]] = []
    for subtask in subtasks:
        subtask_id = str(subtask.get("id") or "")
        for output in subtask.get("outputs", []):
            output_name = str(output)
            if f"{subtask_id}.{output_name}" not in consumed:
                candidates.append((subtask_id, output_name))
    if len(candidates) != len(required):
        raise ArtifactBindingError(
            "Public deliverables cannot be bound one-to-one to terminal plan outputs: "
            f"required={len(required)}, terminal_outputs={len(candidates)}"
        )

    bindings: list[ArtifactBinding] = []
    for required_name, (subtask_id, output_name) in zip(required, candidates, strict=True):
        _safe_relative(required_name)
        flow_name = str(subtask_to_flow.get(subtask_id) or "")
        run_var = str(subtask_to_run.get(subtask_id) or "")
        if not flow_name or not run_var:
            raise ArtifactBindingError(
                f"Main compilation has no runtime binding for subtask {subtask_id}"
            )
        bindings.append(
            ArtifactBinding(
                required_name=required_name,
                subtask_id=subtask_id,
                flow_name=flow_name,
                run_var=run_var,
                flow_output=output_name,
            )
        )
    return tuple(bindings)


def _flow_result(
    execution_result: Any,
    binding: ArtifactBinding,
    *,
    binding_count: int,
) -> dict[str, Any]:
    if not isinstance(execution_result, dict):
        raise ArtifactBindingError("Executor result is not a named artifact mapping")
    if binding.flow_output in execution_result:
        return execution_result
    for key in (binding.flow_name, binding.run_var):
        value = execution_result.get(key)
        if isinstance(value, dict):
            return value
    raise ArtifactBindingError(
        f"Executor result has no Flow result for {binding.subtask_id}/{binding.flow_name}"
    )


def _align_public_template_columns(
    value: pd.DataFrame,
    workspace: Path,
    required_name: str,
) -> pd.DataFrame:
    """Apply only public sample headers, never public sample rows."""
    required = Path(required_name)
    sample = workspace / required.parent / f"sample_{required.name}"
    if not sample.exists() or sample.suffix.lower() != ".csv":
        return value
    try:
        expected = [str(column) for column in pd.read_csv(sample, nrows=0).columns]
    except Exception:
        return value
    if not expected or list(map(str, value.columns)) == expected:
        return value

    def normalized(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    available = {normalized(str(column)): str(column) for column in value.columns}
    selected: list[str] = []
    for target in expected:
        source = available.get(normalized(target), "")
        if not source:
            return value
        selected.append(source)
    aligned = value.loc[:, selected].copy()
    aligned.columns = expected
    return aligned


def materialize_required_artifacts(
    execution_result: Any,
    bindings: tuple[ArtifactBinding, ...],
    *,
    workspace: Path,
    run_dir: Path,
) -> tuple[Artifact, ...]:
    result_dir = workspace / "result"
    artifacts: list[Artifact] = []
    for binding in bindings:
        flow_result = _flow_result(
            execution_result, binding, binding_count=len(bindings)
        )
        value = flow_result.get(binding.flow_output)
        if not isinstance(value, pd.DataFrame):
            raise ArtifactBindingError(
                f"Bound output {binding.subtask_id}.{binding.flow_output} is not a DataFrame"
            )
        if len(value.columns) == 0:
            raise ArtifactBindingError(
                f"Bound output {binding.subtask_id}.{binding.flow_output} has no columns"
            )
        value = _align_public_template_columns(
            value,
            workspace,
            binding.required_name,
        )
        relative = _safe_relative(binding.required_name)
        destination = result_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        value.to_csv(destination, index=False)
        try:
            reopened = pd.read_csv(destination)
        except Exception as exc:  # noqa: BLE001
            raise ArtifactBindingError(
                f"Materialized artifact is not evaluator-readable CSV: {binding.required_name}"
            ) from exc
        if list(reopened.columns) != [str(column) for column in value.columns]:
            raise ArtifactBindingError(
                f"Materialized artifact changed columns: {binding.required_name}"
            )
        artifacts.append(
            Artifact(
                kind="result_file",
                uri=destination.relative_to(run_dir).as_posix(),
                sha256=_sha256(destination),
                media_type=mimetypes.guess_type(destination.name)[0] or "text/csv",
                metadata={
                    "required_name": binding.required_name,
                    "binding": binding.to_dict(),
                    "row_count": int(len(reopened)),
                    "columns": [str(column) for column in reopened.columns],
                },
            )
        )
    return tuple(artifacts)
