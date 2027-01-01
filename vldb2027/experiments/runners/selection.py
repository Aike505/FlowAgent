"""Consistent benchmark task ID selection for run and evaluation CLIs."""

from __future__ import annotations

from collections.abc import Iterable


def normalize_task_ids(values: Iterable[str], benchmark: str) -> list[str]:
    """Accept full task IDs and comma-separated numeric aliases.

    Examples: --select infiagent-0 infiagent-2
              --select 0,2,5
    """
    ids: list[str] = []
    seen: set[str] = set()
    for raw in values:
        for piece in str(raw).split(","):
            task_id = piece.strip()
            if not task_id:
                continue
            if task_id.isdecimal():
                task_id = f"{benchmark}-{int(task_id)}"
            if task_id not in seen:
                seen.add(task_id)
                ids.append(task_id)
    return ids


def filter_selected(
    available: list,
    requested: Iterable[str],
    *,
    label: str = "task",
) -> list:
    """Preserve dataset order; reject missing/invalid selections."""
    ids = list(dict.fromkeys(requested))
    if not ids:
        return available
    requested_set = set(ids)
    filtered = [item for item in available if item.task_id in requested_set]
    missing = requested_set - {item.task_id for item in filtered}
    if missing:
        raise ValueError(
            f"Unknown or ineligible {label} IDs: " + ", ".join(sorted(missing))
        )
    return filtered
