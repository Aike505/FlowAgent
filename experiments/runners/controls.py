from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from experiments.runners.schemas import TaskSpec


PROJECT_ROOT = Path(__file__).resolve().parents[2]
APPLICABILITY_PATH = (
    PROJECT_ROOT / "experiments" / "configs" / "dataset_method_applicability_v1_2.yaml"
)


@dataclass(frozen=True)
class ProtocolSelection:
    tasks: list[TaskSpec]
    protocol_files: dict[str, Path]
    eligibility: dict[str, Any]
    applicability: dict[str, Any]


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Frozen protocol file is missing: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Protocol file must contain a mapping: {path}")
    return payload


def _eligibility_path(benchmark: str) -> Path:
    return (
        PROJECT_ROOT
        / "data"
        / "processed"
        / benchmark
        / "eligibility.v1.2.yaml"
    )


def apply_protocol_controls(
    tasks: Iterable[TaskSpec],
    *,
    benchmark: str,
    method: str,
    split: str,
    enforce: bool = True,
) -> ProtocolSelection:
    """Apply frozen task eligibility and Dataset x Method applicability.

    The controls inspect public task identifiers and metadata only.  EvalSpec and
    private benchmark assets are deliberately unavailable to this module.
    """

    all_tasks = list(tasks)
    if not enforce:
        return ProtocolSelection(all_tasks, {}, {}, {})

    eligibility_path = _eligibility_path(benchmark)
    eligibility = _load_yaml(eligibility_path)
    applicability = _load_yaml(APPLICABILITY_PATH)

    if eligibility.get("benchmark") != benchmark or eligibility.get("split") != split:
        raise ValueError(
            f"Eligibility protocol does not match {benchmark}/{split}: {eligibility_path}"
        )
    cells = applicability.get("cells", {})
    cell = cells.get(benchmark, {}).get(method)
    if not isinstance(cell, dict):
        raise ValueError(f"Dataset x Method cell is not declared: {benchmark} x {method}")
    if cell.get("status") != "applicable":
        raise ValueError(
            f"Dataset x Method cell is not applicable: {benchmark} x {method} "
            f"({cell.get('reason', 'no reason recorded')})"
        )

    by_id = {task.task_id: task for task in all_tasks}
    if eligibility.get("include_all_prepared") is True:
        expected = int(eligibility.get("eligible_count", -1))
        selected = all_tasks
        if expected != len(selected):
            raise ValueError(
                f"Frozen eligible count changed for {benchmark}: expected {expected}, "
                f"found {len(selected)}"
            )
    else:
        audit = eligibility.get("task_audit", [])
        if not isinstance(audit, list):
            raise ValueError("eligibility.task_audit must be a list")
        audited_ids = [str(item.get("task_id") or "") for item in audit]
        if len(audited_ids) != len(set(audited_ids)) or set(audited_ids) != set(by_id):
            raise ValueError(
                f"Eligibility audit must cover every prepared {benchmark} task exactly once"
            )
        selected_ids = {
            str(item["task_id"])
            for item in audit
            if str(item.get("decision") or "") == "include"
        }
        selected = [task for task in all_tasks if task.task_id in selected_ids]
        expected = int(eligibility.get("eligible_count", -1))
        if expected != len(selected):
            raise ValueError(
                f"Eligibility audit count mismatch for {benchmark}: expected {expected}, "
                f"found {len(selected)}"
            )

    return ProtocolSelection(
        tasks=selected,
        protocol_files={
            "eligibility": eligibility_path,
            "dataset_method_applicability": APPLICABILITY_PATH,
        },
        eligibility=eligibility,
        applicability=cell,
    )
