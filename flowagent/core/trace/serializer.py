from __future__ import annotations

import hashlib
import math
import re
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from flowagent.core.trace.config import TraceConfig, TraceContext
from flowagent.core.trace.persistence import artifact_path_for, persist_full_trace_value


_OUTPUT_PORT = re.compile(r"out_\d+$")
_MAX_DEPTH = 6
_MAX_ITEMS = 500


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    if value is pd.NA:
        return None
    return value


def _records(
    frame: pd.DataFrame,
    config: TraceConfig,
    budget: list[int],
) -> list[dict[str, Any]]:
    records = frame.to_dict(orient="records")
    return [
        {
            str(key): _bounded_summary(item, config, depth=1, budget=budget)
            for key, item in record.items()
        }
        for record in records
    ]


def _table_summary(
    value: pd.DataFrame | pd.Series,
    config: TraceConfig,
    budget: list[int],
) -> dict[str, Any]:
    source_type = "series" if isinstance(value, pd.Series) else "dataframe"
    if isinstance(value, pd.Series):
        column_name = str(value.name) if value.name is not None else "value"
        frame = value.to_frame(name=column_name)
    else:
        frame = value

    row_count, column_count = frame.shape
    selected_columns = list(frame.columns[: config.max_columns])
    selected = frame.loc[:, selected_columns]
    columns = [str(column) for column in selected_columns]
    dtypes = {str(column): str(frame[column].dtype) for column in selected_columns}
    is_small = row_count <= config.inline_max_rows and column_count <= config.max_columns
    summary: dict[str, Any] = {
        "type": "table",
        "source_type": source_type,
        "row_count": int(row_count),
        "column_count": int(column_count),
        "columns": columns,
        "dtypes": dtypes,
    }
    if column_count > config.max_columns:
        summary["total_column_count"] = int(column_count)
    if is_small:
        summary["rows"] = _records(selected, config, budget)
        summary["truncated"] = False
    else:
        summary["preview"] = _records(selected.head(config.preview_rows), config, budget)
        summary["truncated"] = True
    return summary


def _array_summary(value: np.ndarray, config: TraceConfig, budget: list[int]) -> dict[str, Any]:
    flat = value.reshape(-1)
    preview_count = min(config.preview_rows, flat.size)
    preview = [
        _bounded_summary(item, config, depth=1, budget=budget)
        for item in flat[:preview_count].tolist()
    ]
    return {
        "type": "ndarray",
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "preview": preview,
        "truncated": bool(flat.size > preview_count),
    }


def _file_summary(path: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"type": "file", "path": path.name}
    if path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        summary.update({"size_bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    else:
        summary["exists"] = False
    return summary


def _bounded_summary(
    value: Any,
    config: TraceConfig,
    *,
    depth: int = 0,
    budget: list[int] | None = None,
) -> Any:
    if budget is None:
        budget = [_MAX_ITEMS]
    if budget[0] <= 0:
        return {"type": type(value).__name__, "truncated": True, "reason": "item_budget"}
    budget[0] -= 1
    scalar = _json_scalar(value)
    if scalar is not value or scalar is None or isinstance(scalar, (bool, int, float, str)):
        if isinstance(scalar, str) and len(scalar) > config.max_text_chars:
            return {
                "type": "text",
                "preview": scalar[: config.max_text_chars],
                "original_length": len(scalar),
                "truncated": True,
            }
        return scalar
    if depth >= _MAX_DEPTH:
        return {"type": type(value).__name__, "truncated": True, "reason": "max_depth"}
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return _table_summary(value, config, budget)
    if isinstance(value, np.ndarray):
        return _array_summary(value, config, budget)
    if isinstance(value, Path):
        return _file_summary(value)
    if isinstance(value, dict):
        items = list(value.items())
        if len(items) <= config.inline_max_rows:
            return {
                str(key): _bounded_summary(item, config, depth=depth + 1, budget=budget)
                for key, item in items
            }
        return {
            "type": "mapping",
            "length": len(items),
            "preview": {
                str(key): _bounded_summary(item, config, depth=depth + 1, budget=budget)
                for key, item in items[: config.preview_rows]
            },
            "truncated": True,
        }
    if isinstance(value, (list, tuple, set)):
        items = sorted(value, key=repr) if isinstance(value, set) else list(value)
        if len(items) <= config.inline_max_rows:
            return [
                _bounded_summary(item, config, depth=depth + 1, budget=budget)
                for item in items
            ]
        return {
            "type": "sequence",
            "length": len(items),
            "preview": [
                _bounded_summary(item, config, depth=depth + 1, budget=budget)
                for item in items[: config.preview_rows]
            ],
            "truncated": True,
        }
    text = repr(value)
    return {
        "type": type(value).__name__,
        "preview": text[: config.max_text_chars],
        "original_length": len(text),
        "truncated": len(text) > config.max_text_chars,
    }


def summarize_trace_value(value: Any, config: TraceConfig) -> object:
    """Build a bounded, strict-JSON-compatible summary."""

    return _bounded_summary(value, config)


def _needs_full_artifact(value: Any, config: TraceConfig) -> bool:
    if isinstance(value, pd.DataFrame):
        return len(value) > config.inline_max_rows or len(value.columns) > config.max_columns
    if isinstance(value, pd.Series):
        return len(value) > config.inline_max_rows
    if isinstance(value, np.ndarray):
        return value.size > config.inline_max_rows
    if isinstance(value, str):
        return len(value) > config.max_text_chars
    return False


def serialize_trace_value(
    value: Any,
    *,
    context: TraceContext,
    config: TraceConfig,
) -> object:
    """Combine the bounded summary with an optional Full-mode artifact reference."""

    summary = summarize_trace_value(value, config)
    if config.mode != "full" or not _needs_full_artifact(value, config):
        return summary
    if context.run_dir is None:
        raise ValueError("Full trace mode requires TraceContext.run_dir")

    base_path = artifact_path_for(
        run_dir=context.run_dir,
        task_id=context.task_id,
        step_index=context.step_index,
        result_var=context.result_var,
        output_name=context.output_name,
        suffix="",
    )
    artifact = persist_full_trace_value(
        value,
        artifact_path=base_path,
        relative_to=context.run_dir,
    )
    if isinstance(summary, dict):
        return {**summary, **artifact}
    return {"value_summary": summary, **artifact}


def serialize_trace_outputs(
    outputs: Any,
    *,
    context: TraceContext,
    config: TraceConfig,
) -> dict[str, object]:
    """Serialize every named output port independently."""

    if isinstance(outputs, dict) and outputs and all(_OUTPUT_PORT.fullmatch(str(key)) for key in outputs):
        port_values = outputs.items()
    else:
        port_values = (("out_1", outputs),)
    return {
        str(output_name): serialize_trace_value(
            value,
            context=replace(context, output_name=str(output_name)),
            config=config,
        )
        for output_name, value in port_values
    }
