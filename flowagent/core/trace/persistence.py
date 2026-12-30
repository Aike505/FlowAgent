from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _safe_component(value: object, fallback: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "")).strip("._")
    return text or fallback


def artifact_path_for(
    *,
    run_dir: Path,
    task_id: str,
    step_index: int,
    result_var: str | None,
    output_name: str,
    suffix: str,
) -> Path:
    task_component = _safe_component(task_id, "task")
    result_component = _safe_component(result_var, "result")
    output_component = _safe_component(output_name, "out_1")
    filename = f"step_{step_index:03d}_{result_component}_{output_component}{suffix}"
    return run_dir / "artifacts" / "intermediate" / task_component / filename


def _relative_artifact_ref(path: Path, relative_to: Path) -> str:
    root = relative_to.resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(f"Trace artifact must stay inside the Run directory: {path}") from exc


def persist_full_trace_value(
    value: Any,
    *,
    artifact_path: Path,
    relative_to: Path,
) -> dict[str, Any]:
    """Persist one complete large value and return a portable artifact reference."""

    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(value, pd.Series):
        frame = value.to_frame(name=str(value.name) if value.name is not None else "value")
        metadata = {"artifact_object_type": "series", "series_name": value.name}
        value = frame
    else:
        metadata = {}

    if isinstance(value, pd.DataFrame):
        parquet_path = artifact_path.with_suffix(".parquet")
        try:
            value.to_parquet(parquet_path, index=False)
            return {
                **metadata,
                "artifact_ref": _relative_artifact_ref(parquet_path, relative_to),
                "artifact_format": "parquet",
            }
        except Exception as exc:  # noqa: BLE001 - the documented fallback is deliberate
            if parquet_path.exists():
                parquet_path.unlink()
            jsonl_path = artifact_path.with_suffix(".jsonl")
            value.to_json(jsonl_path, orient="records", lines=True, force_ascii=False)
            return {
                **metadata,
                "artifact_ref": _relative_artifact_ref(jsonl_path, relative_to),
                "artifact_format": "jsonl",
                "fallback_reason": f"parquet_write_failed: {exc}",
            }

    if isinstance(value, np.ndarray):
        npy_path = artifact_path.with_suffix(".npy")
        np.save(npy_path, value, allow_pickle=False)
        return {
            "artifact_ref": _relative_artifact_ref(npy_path, relative_to),
            "artifact_format": "npy",
        }

    if isinstance(value, str):
        text_path = artifact_path.with_suffix(".txt")
        text_path.write_text(value, encoding="utf-8")
        return {
            "artifact_ref": _relative_artifact_ref(text_path, relative_to),
            "artifact_format": "txt",
        }

    json_path = artifact_path.with_suffix(".json")
    json_path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "artifact_ref": _relative_artifact_ref(json_path, relative_to),
        "artifact_format": "json",
    }
