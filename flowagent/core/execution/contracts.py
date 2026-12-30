from __future__ import annotations

from dataclasses import asdict, dataclass, field as dataclass_field
from typing import Any, Mapping

import pandas as pd
from pandas.api import types as ptypes

from flowagent.core.execution.artifact_store import observed_metadata
from flowagent.core.execution.graph import ExecutionNode


@dataclass(frozen=True)
class ContractCheck:
    stage: str
    status: str
    node_id: str
    operator: str
    port: str
    artifact_ref: str = ""
    field: str = ""
    expected: Any = None
    observed: Any = None
    message: str = ""
    checks: tuple[Mapping[str, Any], ...] = dataclass_field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return self.status in {"pass", "not_declared"}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_NUMERIC_OPERATORS = {
    "correlation_matrix",
    "count_within_standard_deviation",
    "detect_outliers_zscore",
    "distribution_moments",
    "independent_ttest",
}


def _dtype_family(dtype: Any) -> str:
    if ptypes.is_bool_dtype(dtype):
        return "boolean"
    if ptypes.is_numeric_dtype(dtype):
        return "numeric"
    if ptypes.is_datetime64_any_dtype(dtype):
        return "datetime"
    if ptypes.is_string_dtype(dtype) or ptypes.is_object_dtype(dtype) or ptypes.is_categorical_dtype(dtype):
        return "string"
    return "other"


class RuntimeContractGuard:
    """Producer-output and edge-specific consumer compatibility checks."""

    def __init__(self, operators: Mapping[str, Mapping[str, Any]]) -> None:
        self.operators = operators

    def check_consumer(
        self,
        node: ExecutionNode,
        resolved_args: Mapping[str, Any],
        artifact_refs: Mapping[str, str],
    ) -> list[ContractCheck]:
        checks: list[ContractCheck] = []
        required = self._required_fields(node, resolved_args)
        for port, fields in required.items():
            value = resolved_args.get(port)
            if not isinstance(value, pd.DataFrame):
                checks.append(
                    ContractCheck(
                        stage="consumer_edge",
                        status="fail",
                        node_id=node.node_id,
                        operator=node.operator_name,
                        port=port,
                        artifact_ref=artifact_refs.get(port, ""),
                        expected="pd.DataFrame",
                        observed=type(value).__name__,
                        message="Required input port is not a DataFrame",
                    )
                )
                continue
            missing = [field for field in fields if field not in value.columns]
            if missing:
                checks.append(
                    ContractCheck(
                        stage="consumer_edge",
                        status="fail",
                        node_id=node.node_id,
                        operator=node.operator_name,
                        port=port,
                        artifact_ref=artifact_refs.get(port, ""),
                        field=missing[0],
                        expected={"required_fields": list(fields)},
                        observed={"fields": [str(item) for item in value.columns]},
                        message=f"Missing required field(s): {missing}",
                    )
                )
                continue
            numeric_fields = self._numeric_fields(node, port, resolved_args)
            incompatible = [
                field
                for field in numeric_fields
                if field in value.columns and not ptypes.is_numeric_dtype(value[field].dtype)
            ]
            if incompatible:
                field = incompatible[0]
                checks.append(
                    ContractCheck(
                        stage="consumer_edge",
                        status="fail",
                        node_id=node.node_id,
                        operator=node.operator_name,
                        port=port,
                        artifact_ref=artifact_refs.get(port, ""),
                        field=field,
                        expected="numeric",
                        observed=str(value[field].dtype),
                        message="Input field has an incompatible dtype",
                    )
                )
                continue
            checks.append(
                ContractCheck(
                    stage="consumer_edge",
                    status="pass",
                    node_id=node.node_id,
                    operator=node.operator_name,
                    port=port,
                    artifact_ref=artifact_refs.get(port, ""),
                    expected={"required_fields": list(fields)},
                    observed=observed_metadata(value),
                )
            )

        checks.extend(self._check_shared_keys(node, resolved_args, artifact_refs))
        return checks

    def check_producer(
        self,
        node: ExecutionNode,
        outputs: Mapping[str, Any],
    ) -> list[ContractCheck]:
        checks: list[ContractCheck] = []
        card = dict(self.operators.get(node.operator_name, {}).get("card", {}))
        declared_ports = {
            str(item.get("portId") or item.get("name") or "")
            for item in dict(card.get("returns", {})).get("output_ports", ())
            if item.get("portId") or item.get("name")
        }
        if not declared_ports:
            declared_ports = {"out_1"}
        for port in sorted(declared_ports):
            value = outputs.get(port)
            if value is None:
                checks.append(
                    ContractCheck(
                        stage="producer_output",
                        status="fail",
                        node_id=node.node_id,
                        operator=node.operator_name,
                        port=port,
                        expected="declared output port",
                        observed=list(outputs),
                        message=f"Operator did not produce declared port '{port}'",
                    )
                )
                continue
            expected_fields = tuple(node.expected_output_fields.get(port, ()))
            if expected_fields and isinstance(value, pd.DataFrame):
                missing = [field for field in expected_fields if field not in value.columns]
                if missing:
                    checks.append(
                        ContractCheck(
                            stage="producer_output",
                            status="fail",
                            node_id=node.node_id,
                            operator=node.operator_name,
                            port=port,
                            field=missing[0],
                            expected={"required_fields": list(expected_fields)},
                            observed=observed_metadata(value),
                            message=f"Producer output is missing declared field(s): {missing}",
                        )
                    )
                    continue
            expected_type = next(
                (
                    str(item.get("dataType") or item.get("data_type") or "")
                    for item in dict(card.get("returns", {})).get("output_ports", ())
                    if str(item.get("portId") or item.get("name") or "") == port
                ),
                "",
            )
            if expected_type in {"pd.DataFrame", "dataframe"} and not isinstance(value, pd.DataFrame):
                checks.append(
                    ContractCheck(
                        stage="producer_output",
                        status="fail",
                        node_id=node.node_id,
                        operator=node.operator_name,
                        port=port,
                        expected=expected_type,
                        observed=type(value).__name__,
                        message="Producer output type is incompatible with its Card",
                    )
                )
                continue
            checks.append(
                ContractCheck(
                    stage="producer_output",
                    status="pass" if expected_fields or expected_type else "not_declared",
                    node_id=node.node_id,
                    operator=node.operator_name,
                    port=port,
                    expected={
                        "fields": list(expected_fields),
                        "type": expected_type or "not_declared",
                    },
                    observed=observed_metadata(value),
                )
            )
        return checks

    def _required_fields(
        self,
        node: ExecutionNode,
        args: Mapping[str, Any],
    ) -> dict[str, tuple[str, ...]]:
        dataframe_ports = [
            name for name, value in args.items() if isinstance(value, pd.DataFrame)
        ]
        if not dataframe_ports:
            return {}
        if node.operator_name == "format_metric_leaders":
            key_col = str(args.get("key_col") or "player_id")
            metric_cols = [str(value) for value in args.get("metric_cols", ())]
            leader_ports = ("games", "runs", "hits", "home_runs")
            result: dict[str, tuple[str, ...]] = {}
            for index, port in enumerate(leader_ports):
                if port in dataframe_ports:
                    metric = metric_cols[index] if index < len(metric_cols) else ""
                    result[port] = tuple(
                        value for value in (key_col, metric) if value
                    )
            if "players" in dataframe_ports:
                result["players"] = (
                    key_col,
                    str(args.get("first_name_col") or "name_first"),
                    str(args.get("last_name_col") or "name_last"),
                )
            return result
        primary = "df" if "df" in dataframe_ports else "input" if "input" in dataframe_ports else dataframe_ports[0]
        result: dict[str, list[str]] = {name: [] for name in dataframe_ports}

        def add(port: str, value: Any) -> None:
            if port not in result:
                return
            values = value if isinstance(value, (list, tuple)) else [value]
            for item in values:
                if isinstance(item, str) and item not in result[port]:
                    result[port].append(item)

        for key in ("col", "cols", "columns", "fields", "by", "group_by", "group_cols", "value_col", "subset", "target", "features"):
            if key in args:
                add(primary, args[key])
        if "col_a" in args:
            add("sample_a" if "sample_a" in result else primary, args["col_a"])
        if "col_b" in args:
            target = "sample_b" if "sample_b" in result else dataframe_ports[-1]
            add(target, args["col_b"])
        if "left_col" in args:
            add("left" if "left" in result else primary, args["left_col"])
        if "right_col" in args:
            add("right" if "right" in result else dataframe_ports[-1], args["right_col"])
        for key in ("keys", "on", "key"):
            if key in args:
                for port in dataframe_ports:
                    add(port, args[key])
        return {name: tuple(values) for name, values in result.items()}

    def _numeric_fields(
        self,
        node: ExecutionNode,
        port: str,
        args: Mapping[str, Any],
    ) -> tuple[str, ...]:
        if node.operator_name not in _NUMERIC_OPERATORS:
            return ()
        if node.operator_name == "independent_ttest":
            field = args.get("col_a" if port == "sample_a" else "col_b")
            return (str(field),) if isinstance(field, str) else ()
        values = args.get("col") or args.get("columns") or args.get("cols")
        if values is None:
            return ()
        if isinstance(values, (list, tuple)):
            return tuple(str(value) for value in values)
        return (str(values),)

    def _check_shared_keys(
        self,
        node: ExecutionNode,
        args: Mapping[str, Any],
        artifact_refs: Mapping[str, str],
    ) -> list[ContractCheck]:
        key_value = args.get("keys", args.get("on"))
        frames = [(name, value) for name, value in args.items() if isinstance(value, pd.DataFrame)]
        if key_value is None or len(frames) < 2:
            return []
        keys = key_value if isinstance(key_value, (list, tuple)) else [key_value]
        for key in keys:
            families: list[tuple[str, str, str]] = []
            for port, frame in frames:
                if key not in frame.columns:
                    continue
                families.append((port, _dtype_family(frame[key].dtype), str(frame[key].dtype)))
            if len({family for _, family, _ in families}) > 1:
                port, _, dtype = families[-1]
                return [
                    ContractCheck(
                        stage="consumer_edge",
                        status="fail",
                        node_id=node.node_id,
                        operator=node.operator_name,
                        port=port,
                        artifact_ref=artifact_refs.get(port, ""),
                        field=str(key),
                        expected={frames[0][0]: families[0][2], "compatibility": "same dtype family"},
                        observed={item_port: item_dtype for item_port, _, item_dtype in families},
                        message="Shared key fields have incompatible dtype families",
                    )
                ]
        return [
            ContractCheck(
                stage="consumer_edge",
                status="pass",
                node_id=node.node_id,
                operator=node.operator_name,
                port="shared_keys",
                expected={"keys": [str(key) for key in keys], "compatibility": "same dtype family"},
                observed={
                    port: {str(key): str(frame[key].dtype) for key in keys if key in frame.columns}
                    for port, frame in frames
                },
            )
        ]
