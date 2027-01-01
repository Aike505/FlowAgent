"""Compact descriptions of actual tables and predicted output schemas."""
from __future__ import annotations

import json
import pandas as pd
import numpy as np


def _scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (bool, int, float)):
        return value
    return str(value)[:96]


from .table_profile import logical_hint


def get_table_summary(frame: pd.DataFrame, table_name: str) -> dict:
    """Describe real columns and at most two original rows; no statistical inference."""
    columns = []
    keys = []
    n = len(frame)
    # Retain exact schema. Avoid attributing sampled frequencies to the population.
    bounded = n > 100_000 or frame.size > 2_000_000
    ambiguous = not frame.columns.is_unique or len(set(map(str,frame.columns))) != len(frame.columns)
    for i, name in enumerate(frame.columns):
        series = frame.iloc[:, i]
        hint = logical_hint(name, series)
        if bounded:
            columns.append({"name": str(name), "dtype": str(series.dtype),
                            "logical_type": hint, "logical_source": "inferred" if hint != "unknown" else "unknown"})
            continue
        valid = series.dropna()
        hashable = True
        try:
            unique = int(valid.nunique())
        except TypeError:  # object columns can contain lists or dictionaries
            hashable = False
            valid = valid.map(str)
            unique = int(valid.nunique())
        column = {"name": str(name), "dtype": str(series.dtype),
                  "missing": int(series.isna().sum()), "unique": unique}
        column.update(missing_ratio=column["missing"]/n if n else None,
                      distinct_ratio=unique/n if n and hashable else None,
                      logical_type=hint, logical_source="inferred" if hint != "unknown" else "unknown")
        if not hashable:
            column.pop("unique")
        column["nullable_observed"] = bool(column["missing"])
        if not pd.api.types.is_numeric_dtype(series):
            column["blank_count"] = sum(1 for x in series if isinstance(x,str) and not x.strip())
        if n and hashable and unique == n and not ambiguous and not column.get("blank_count"):
            keys.append(str(name))
        if not isinstance(name, str):
            column["column_label"] = _scalar(name)
            column["column_label_type"] = type(name).__name__
        if not valid.empty and i < 64:
            if ((pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))
                    or pd.api.types.is_datetime64_any_dtype(series)):
                column["range"] = [_scalar(valid.min()), _scalar(valid.max())]
                column["examples"] = [_scalar(v) for v in valid.drop_duplicates().head(3)]
            else:
                column["top_values"] = [{"value": _scalar(v), "count": int(n)}
                                        for v, n in valid.value_counts().head(3).items()]
        columns.append(column)
    return {"table_name": str(table_name), "shape": list(map(int, frame.shape)), "columns": columns,
            "source": "observed", "schema_ambiguous": ambiguous,
            "statistics_scope":"deferred" if bounded else "full_input",
            "candidate_keys": keys, "profile_limited": bounded or len(columns) > 64,
            **({"sample_rows": [[_scalar(value) for value in row]
                               for row in frame.head(2).itertuples(index=False, name=None)]}
               if len(columns) <= 64 else {})}


def predict_table_summary(state, table_name, *, input_summary=None, operator_name=""):
    """Use existing card/parameter-derived fields; never fabricate observed values."""
    fields = list(state.get("available_fields") or [])
    dtypes = state.get("dtypes", {})
    # Unknown unless the producer supplied a postcondition. Guide uses TableState.summary.
    rows = state.get("row_count")
    unknown_width = "available_fields" not in state or state.get("schema_known") is False
    return {"table_name": table_name, "source": "contract_predicted", "shape": [rows, None if unknown_width else len(fields)],
            "columns": [{"name": c, "dtype": dtypes.get(c)} for c in fields]}


def _serialize(summary, state):
    rows, cols = summary["shape"]
    lines = [f"Table: {json.dumps(summary['table_name'], ensure_ascii=False)}", f"State: {state}",
             f"Shape: {rows if rows is not None else 'unknown'} rows × {cols if cols is not None else 'unknown'} columns",
             "Columns:"]
    for col in summary["columns"]:
        parts = [json.dumps(col["name"], ensure_ascii=False), col.get("dtype") or "unknown"]
        parts += [f"{key}={json.dumps(col[key], ensure_ascii=False, default=str, separators=(',', ':'))}"
                  for key in ("column_label", "column_label_type", "missing", "unique", "range", "examples", "top_values", "comment") if key in col]
        if state == "observed":
            parts += [f"{key}={json.dumps(value, ensure_ascii=False, separators=(',', ':'))}"
                      for key, value in col.get("statistics", {}).items()]
        lines.append(" | ".join(parts))
    if state == "predicted" and summary.get("hypothesis"):
        lines.append("Unverified model hypothesis (never excludes a binding): " +
                     json.dumps(summary["hypothesis"], ensure_ascii=False))
    if state == "predicted" and summary.get("unverified_names"):
        lines.append("Unverified model guesses (may be absent): " +
                     json.dumps(summary["unverified_names"], ensure_ascii=False))
    if state == "observed" and "sample_rows" in summary:
        lines.append("sample_rows (in column order): " + json.dumps(summary["sample_rows"], ensure_ascii=False, default=str, separators=(",", ":")))
    if state == "observed" and summary.get("task_statistics"):
        lines.append("Task Statistics: " + json.dumps(summary["task_statistics"], ensure_ascii=False, separators=(",", ":")))
    if summary.get("comment"):
        lines.append("Comment: " + str(summary["comment"]))
    return "\n".join(lines)


def serialize_table_summary(summary):
    return _serialize(summary, "observed")


def serialize_predicted_summary(summary):
    return _serialize(summary, "predicted")


def planning_schema(summary, reference=None, *, observed=True, artifact_type="pd.DataFrame"):
    return {"logical_name": summary["table_name"], "table_name": summary["table_name"], "source_artifact": reference,
            "artifact_type": artifact_type, "row_count": summary["shape"][0],
            "columns": [c["name"] for c in summary["columns"]],
            "dtypes": {} if summary.get("schema_ambiguous") else {c["name"]: c["dtype"] for c in summary["columns"] if c.get("dtype")},
            "table_summary": summary, "summary_observed": observed}


def summary_from_schema(schema, name="table"):
    if "table_summary" in schema:
        return schema["table_summary"]
    fields = schema.get("columns", [])
    rows = schema.get("row_count")
    columns = [{"name": str(c), "dtype": schema.get("dtypes", {}).get(c),
                **({"comment": schema["column_comments"][c]} if c in schema.get("column_comments", {}) else {})} for c in fields]
    return {"table_name": schema.get("logical_name") or schema.get("table_name") or name,
            "shape": [rows if isinstance(rows, int) else None, len(fields)], "columns": columns,
            **({"comment": schema["table_comment"]} if schema.get("table_comment") else {})}


def with_step_statistics(summary, frame, step):
    """Return a new summary for this step only; do not mutate cached summaries."""
    from flowagent.core.table_statistics import get_column_statistics, get_task_statistics
    task = step.get("statistical_task")
    fields = step.get("required_fields") or None
    columns = get_column_statistics(frame, fields, task=task)
    detail = get_task_statistics(frame, task, fields, group_field=step.get("statistical_group"))
    return {**summary, "columns": [
        {**col, **({"statistics": columns[col["name"]]} if col["name"] in columns else {})}
        for col in summary["columns"]], **({"task_statistics": detail} if detail else {})}


def input_snapshot(step, schema, nodes):
    """One ordered source for selection, grammar and evidence."""
    for name in step.get("input_artifacts", []):
        if name in schema:
            source = schema[name]
            yield ({"ref": source.get("source_artifact") or f"contract.{name}",
                    "type": source.get("artifact_type", "pd.DataFrame"),
                    "fields": source.get("columns", [])},
                   summary_from_schema(source, name), bool(source.get("summary_observed")))
    dependencies = set(step.get("dependencies", []))
    for node in nodes:
        if node["step_id"] not in dependencies:
            continue
        ports = node.get("operator_card", {}).get("returns", {}).get("output_ports", [])
        summaries = node.get("table_summaries", {})
        for port in ports or [{"portId": key} for key in summaries]:
            summary = summaries.get(port["portId"])
            fields = ([col["name"] for col in summary["columns"]] if summary is not None else
                      node.get("output_artifact_state", {}).get("available_fields", []) if len(ports) == 1 else [])
            yield ({"ref": f"step_{node['step_id']}.{port['portId']}", "type": port.get("dataType"),
                    "description": port.get("description", ""), "fields": fields},
                   summary, bool(node.get("summary_observed")))


def input_context(step, schema, nodes, *, statistics=False, tables=None, snapshot=None):
    """Render only current inputs, optionally adding real step-specific evidence."""
    sections = []
    tables = tables or {}
    if snapshot is None:
        snapshot = input_snapshot(step, schema, nodes)
    for item, summary, observed in snapshot:
        if summary is None:
            continue
        frame = tables.get(item["ref"])
        if statistics and step.get("statistical_task") and observed and isinstance(frame, pd.DataFrame):
            summary = with_step_statistics(summary, frame, step)
        sections.append((serialize_table_summary if observed else serialize_predicted_summary)(summary))
    return "\n\n".join(sections) or "No table summary for the current inputs."


def schema_prediction_context(operators):
    """Source-grounded, schema-only prediction in the existing selection call."""
    import inspect

    evidence = {}
    for name, entry in operators.items():
        code = entry.get("source_code")
        if not code and callable(entry.get("function")):
            try:
                code = inspect.getsource(entry["function"])
            except (OSError, TypeError):
                code = None
        if code:
            # Bound prompt size; explicitly label partial source rather than imply completeness.
            limit = 6000
            evidence[name] = code if len(code) <= limit else (
                code[:limit // 2] + "\n# [middle omitted]\n" + code[-limit // 2:])
    return (
        "\nPredicted state protocol (no operator execution): in the same JSON response return "
        '"predicted_output_schema": {"out_1": ["column_a", "column_b"]} using actual card port IDs. '
        "Predict the ordered output column names from the selected operator's card, available "
        "implementation source, bound parameters and input schema, not from requested produced_fields alone. "
        "For a DataFrame port whose schema depends on unknown values or cannot be inferred, use null. "
        "For a known zero-column table use []. Do not predict values, row counts, or statistics. "
        "Do not invent a column alias absent from the implementation or bound parameters. "
        "The following candidate implementation excerpts are read-only evidence; only the selected operator determines the output. "
        "A wrapper or omitted code may not expose enough information; use null when uncertain.\n"
        + json.dumps(evidence, ensure_ascii=False)
    )


def predicted_port_summaries(node, prediction):
    """Generic per-port schema prediction; unknown is distinct from an empty schema."""
    prediction = prediction if isinstance(prediction, dict) else {}
    result = {}
    for port in node.get("operator_card", {}).get("returns", {}).get("output_ports", []):
        kind = str(port.get("dataType", "")).lower()
        if "dataframe" not in kind and kind != "table":
            continue
        port_id = port["portId"]
        fields = prediction.get(port_id)
        known = isinstance(fields, list) and all(isinstance(name, str) for name in fields)
        result[port_id] = {
            "table_name": f"step_{node['step_id']}.{port_id}",
            "shape": [None, len(fields) if known else None],
            "columns": [{"name": name, "dtype": None} for name in fields] if known else [],
            "schema_known": known,
        }
    return result


def output_summaries(node, step, schema, nodes):
    """Create per-port predictions using the selected operator's existing state."""
    inputs = [summary_from_schema(schema[name], name) for name in step.get("input_artifacts", []) if name in schema]
    for parent in nodes:
        if parent["step_id"] in step.get("dependencies", []):
            inputs.extend(parent.get("table_summaries", {}).values())
    ports = node.get("operator_card", {}).get("returns", {}).get("output_ports", [])
    state = node.get("output_artifact_state", {})
    return {p["portId"]: predict_table_summary(state if len(ports) == 1 else ({"available_fields": p["fields"]} if p.get("fields") else {}),
                    f"step_{node['step_id']}.{p['portId']}",
                    input_summary=inputs[0] if len(inputs) == 1 else None, operator_name=node["operator_name"])
            for p in ports if "dataframe" in str(p.get("dataType", "")).lower() or str(p.get("dataType", "")).lower() == "table"}



def format_summary(schemas):
    return "\n\n".join((serialize_table_summary if schema.get("summary_observed") else serialize_predicted_summary)(
        summary_from_schema(schema, str(name))) for name, schema in schemas.items())


def read_table_summary(name, source):
    from pathlib import Path
    path = Path(source)
    frame = pd.read_excel(path) if path.suffix.lower() in {".xls", ".xlsx"} else pd.read_csv(path)
    return get_table_summary(frame, name)

from typing import Any, Dict, Optional
from flowagent.schemas.planning import ArtifactState

def propagate_artifact_state(
    step: Dict,
    input_state: ArtifactState,
    operator_name: str,
    suggested_params: Dict[str, Any],
    operator_card: Optional[Dict[str, Any]] = None,
) -> ArtifactState:
    card = operator_card or {}
    # Registry cards built from Python signatures commonly contain an
    # empty produced_fields list.  That means "not declared by the card",
    # not "this capability produces no fields".  Preserve the semantic
    # plan's explicit output contract unless the card declares a non-empty
    # runtime schema.
    card_produced = card.get("produced_fields")
    produced_source = (
        card_produced
        if isinstance(card_produced, (list, tuple)) and card_produced
        else step.get("produced_fields", [])
    )
    produced = [str(value) for value in produced_source]
    card_preserves = card.get("preserves_input_fields")
    preserves = (
        bool(card_preserves)
        if card_preserves is not None
        else bool(step.get("preserves_input_fields", True))
    )
    available = list(input_state.available_fields) if preserves else []
    # Predict stable runtime schemas from the registered operator contract.
    # This keeps AnswerBinding exact instead of leaking semantic aliases such
    # as ``mean_fare`` into the executable interface.
    if operator_name == "descriptive_stats":
        stats = [
            str(value).lower()
            for value in suggested_params.get(
                "stats", ["mean", "median", "std", "min", "max"]
            )
        ]
        aliases = {
            "n_unique": "unique_count",
            "num_unique": "unique_count",
            "frequency": "top_freq",
            "q25": "q1", "q50": "median", "q75": "q3",
            "25%": "q1", "50%": "median", "75%": "q3",
        }
        stats = [aliases.get(value, value) for value in stats]
        columns = suggested_params.get("columns")
        if not isinstance(columns, list):
            columns = [suggested_params.get("col")]
        columns = [value for value in columns if value]
        available = (["column"] if len(columns) > 1 else []) + stats + [
            "value_type"
        ]
        produced = []
        preserves = False
    elif operator_name == "select_columns":
        fields = suggested_params.get("fields")
        if not isinstance(fields, list):
            fields = suggested_params.get("columns", [])
        available = [str(value) for value in fields]
        produced = []
        preserves = False
    elif operator_name == "rename_columns":
        mapping = suggested_params.get("mapping", {})
        available = [mapping.get(field, field) for field in input_state.available_fields]
        produced, preserves = [], False
    elif operator_name == "numeric_interval_decision":
        available = list(input_state.available_fields) + [suggested_params.get("new_col", "is_normal"), "decision"]
        produced, preserves = [], True
    elif operator_name == "mark_train_test_split":
        available = list(input_state.available_fields) + [suggested_params.get("new_col", "is_train")]
        produced, preserves = [], True
    elif operator_name == "one_hot_encode" and suggested_params.get("drop_original"):
        available = [field for field in available if field not in suggested_params.get("columns", [])]
    elif operator_name == "hypothesis_test":
        method = suggested_params.get("test", "normality")
        if method in {"pearson", "spearman"}:
            available = ["test", "correlation_coefficient", "p_value", "relationship_type", "alpha"]
        else:
            available = ["test", "statistic", "p_value", "alpha",
                         "significant" if method == "ttest" else "is_normal"]
        produced, preserves = [], False
    elif operator_name == "simple_regression":
        available = ["task", "random_state", "train_rows", "test_rows"]
        available += (["prediction_accuracy"] if suggested_params.get("task") == "classification"
                      else ["r2_score", "intercept", "mse", "mean_squared_error", "rmse", "root_mean_squared_error"])
        if suggested_params.get("evaluation_metric") == "accuracy":
            available += ["prediction_accuracy", "prediction_threshold"]
        produced, preserves = [], False
    elif operator_name == "independent_ttest":
        available = [
            "test",
            "statistic",
            "p_value",
            "alpha",
            "significance",
            "n_a",
            "n_b",
            "equal_var",
            "alternative",
            "nan_policy",
        ]
        produced = []
        preserves = False
    elif operator_name == "distribution_moments":
        available = [
            "skew",
            "kurtosis",
            "backend",
            "bias",
            "fisher",
            "nan_policy",
        ]
        produced = []
        preserves = False
    elif operator_name == "count_within_standard_deviation":
        available = [
            str(suggested_params.get("new_col") or "count"),
            "column",
            "mean",
            "std",
            "deviations",
            "ddof",
            "inclusive",
        ]
        produced = []
        preserves = False
    elif operator_name == "detect_outliers_zscore":
        available = list(input_state.available_fields) + [
            str(suggested_params.get("zscore_col") or "zscore"),
            "is_outlier",
        ]
        produced = []
        preserves = True
    elif card.get("source") == "dynamic" and card.get("produced_fields"):
        available = [str(value) for value in card["produced_fields"]]
        produced = []
        preserves = False
    if operator_name in {"derive_numeric_column", "bucketize_numeric_column"}:
        new_col = suggested_params.get("new_col")
        if isinstance(new_col, str):
            produced.append(new_col)
    if operator_name == "sum_columns_rowwise":
        new_col = suggested_params.get("new_col")
        if isinstance(new_col, str):
            produced.append(new_col)
    if operator_name == "groupby_aggregate":
        available = []
        aliases = suggested_params.get("output_aliases") or {}
        group_cols = [str(value) for value in suggested_params.get("group_cols", [])]
        produced = (
            group_cols
            + [
                str(aliases.get(field) or field)
                for column, functions in (suggested_params.get("agg_dict") or {}).items()
                for field in ([f"{column}_{fn}" for fn in functions] if isinstance(functions, list) else
                              [f"{column}_{functions}"] if any(isinstance(v, list) for v in (suggested_params.get("agg_dict") or {}).values()) else [column])
            ]
        )
        if not suggested_params.get("agg_dict"):
            produced.append(str(aliases.get("count", "count")))
    available.extend(produced)
    grain = step.get("grain", input_state.grain)
    keys = step.get("keys", input_state.keys)
    if operator_name == "groupby_aggregate":
        grain = tuple(group_cols)
        keys = tuple(group_cols)
    return ArtifactState(
        name=f"C{step.get('step_id')}_output",
        available_fields=tuple(dict.fromkeys(str(value) for value in available)),
        dtypes=_output_dtypes(operator_name, suggested_params, available, input_state.dtypes),
        grain=tuple(str(value) for value in grain),
        keys=tuple(str(value) for value in keys),
        provenance=input_state.provenance + (operator_name,),
        state_source="predicted",
        observation_scope="operator_card_and_parameters",
    )

def _output_dtypes(operator_name, params, available, incoming):
    result = {name: dtype for name, dtype in incoming.items() if name in available}
    if operator_name == "rename_columns":
        mapping = params.get("mapping", {})
        result = {mapping.get(name, name): dtype for name, dtype in incoming.items()
                  if mapping.get(name, name) in available}
    elif operator_name == "bucketize_numeric_column":
        if params.get("new_col"):
            result[params["new_col"]] = "category"
    elif operator_name == "groupby_aggregate":
        result = {name: dtype for name, dtype in result.items() if name in params.get("group_cols", [])}
    elif operator_name == "parse_numeric_columns":
        targets = [params["new_col"]] if params.get("new_col") else params.get("columns", [])
        for name in targets:
            result[name] = "Int64" if params.get("dtype") == "Int64" else "float64"
    elif operator_name == "sum_columns_rowwise":
        import pandas as pd
        if all(pd.api.types.is_numeric_dtype(incoming.get(name, "object")) for name in params.get("columns", [])):
            result[params.get("new_col", "total")] = "float64"
    return {name: dtype for name, dtype in result.items() if name in available}



def execution_shape(value):
    """For model answer formatting: local trace payloads may contain full rows."""
    if isinstance(value, dict):
        if value.get("type") == "table":
            return {
                **{
                    key: value[key]
                    for key in ("type", "row_count", "column_count", "columns", "dtypes")
                    if key in value
                },
                "raw_rows_exposed": 0,
            }
        return {str(key): execution_shape(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return {"type": "sequence", "length": len(value)}
    return {"type": type(value).__name__}


def scalar_answer_evidence(answers):
    """Only final scalar bindings can enter model-assisted presentation."""
    return {
        name: value
        if isinstance(value, (bool, int, float)) or value is None
        else value
        if isinstance(value, str) and len(value) <= 240 and not value.lstrip().startswith(("{", "["))
        else execution_shape(value)
        for name, value in answers.items()
    }


