"""Fail-closed, data-derived answer-to-artifact alignment.

No benchmark IDs, Gold answers, model calls or guessed positional row indices.
This module is shared by deterministic tagged answer rendering and runtime
AnswerBinding resolution; it does not modify analytical computations.
"""
from __future__ import annotations

import math
import re
from numbers import Real
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


_GROUPED_NAME = re.compile(
    r"^(?P<metric>mean|median|std_dev|std|stdev|standard_deviation)_"
    r"(?P<measure>[a-z][a-z0-9_]*)_class_?(?P<group>\d+)$", re.I,
)
_METRIC_ALIASES = {
    "mean": ("mean",),
    "median": ("median",),
    "std": ("std", "stdev", "std_dev", "standard_deviation"),
}
_GROUP_KEYS = {"pclass", "passenger_class", "class"}
_SEMANTIC_FIELDS = {
    "is_normal": "is_normal",
    "is_normal_distribution": "is_normal",
    "relationship_type": "relationship_type",
    "p_value": "p_value",
}


def preferred_semantic_field(
    answer_name: str,
    declared_field: str,
    available_fields: Sequence[str],
    *,
    strict_mode: bool = False,
) -> str | None:
    """Prefer an exact answer-semantic column, never relabel a p-value as yes/no.

    In strict mode a contradictory explicit binding is an error.  In ordinary
    mode the correction is observable as an implicit field resolution.
    Returns None when no unambiguous semantic field exists.
    """
    normalized = re.sub(r"[^a-z0-9]+", "_", answer_name.lower()).strip("_")
    expected = _SEMANTIC_FIELDS.get(normalized)
    if expected is None:
        return None
    candidates = [str(col) for col in available_fields if str(col).lower() == expected]
    if len(candidates) != 1:
        return None
    actual = candidates[0]
    if strict_mode and declared_field != actual:
        raise ValueError(
            f"AnswerBinding {answer_name!r} declares {declared_field!r}, "
            f"but the answer-semantic field is {actual!r}"
        )
    return actual


def _group_equal(value: Any, expected: int) -> bool:
    if isinstance(value, (bool, np.bool_)) or value is None:
        return False
    if isinstance(value, Real):
        return math.isfinite(float(value)) and float(value) == expected
    return isinstance(value, str) and value.strip() == str(expected)


def _frames(value: Any, location: tuple[str, ...] = ()):
    if isinstance(value, pd.DataFrame):
        yield location, value
    elif isinstance(value, Mapping):
        for key, child in value.items():
            yield from _frames(child, location + (str(key),))


def _column_for_metric(frame: pd.DataFrame, metric: str, measure: str) -> str:
    normalized = "std" if metric in _METRIC_ALIASES["std"] else metric
    possibilities = {f"{measure}_{suffix}" for suffix in _METRIC_ALIASES[normalized]}
    matches = [str(col) for col in frame.columns if str(col).lower() in possibilities]
    if len(matches) != 1:
        raise ValueError(
            f"Grouped answer metric {measure}/{metric} needs exactly one column; "
            f"candidates={matches}"
        )
    return matches[0]


def deterministic_grouped_selection(
    execution_result: Any,
    answer_names: Sequence[str],
    precisions: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]] | None:
    """Resolve explicit metric/measure/class tags against a unique group-keyed table.

    Only names such as mean_fare_class1 or std_dev_fare_class2 qualify. The
    group value is read from Pclass/class, never inferred from row position.
    Returns None for unrelated questions; raises on ambiguous or absent
    evidence for a recognized grouped question.
    """
    names = tuple(str(name) for name in answer_names)
    if not names or len(names) != len(set(names)):
        return None
    parsed = [(name, _GROUPED_NAME.fullmatch(name)) for name in names]
    if any(match is None for _, match in parsed):
        return None

    candidates = []
    seen = set()
    for path, frame in _frames(execution_result):
        if id(frame) in seen:
            continue
        seen.add(id(frame))
        group_columns = [str(c) for c in frame.columns if str(c).lower() in _GROUP_KEYS]
        if group_columns:
            if len(group_columns) != 1:
                raise ValueError("Grouped result has ambiguous class key columns")
            candidates.append((path, frame, group_columns[0]))
    if not candidates:
        return None
    if len(candidates) != 1:
        raise ValueError("Grouped answer requires exactly one keyed terminal table")

    path, frame, group_column = candidates[0]
    catalog: list[dict[str, Any]] = []
    selection: dict[str, dict[str, Any]] = {}
    for name, match in parsed:
        assert match is not None
        group_id = int(match.group("group"))
        metric_column = _column_for_metric(
            frame, match.group("metric").lower(), match.group("measure").lower()
        )
        rows = frame.loc[frame[group_column].map(lambda value: _group_equal(value, group_id))]
        if len(rows) != 1:
            raise ValueError(
                f"Grouped answer {name!r} needs exactly one {group_column}={group_id} "
                f"row, got {len(rows)}"
            )
        value = rows.iloc[0][metric_column]
        if isinstance(value, np.generic):
            value = value.item()
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(float(value)):
            raise ValueError(f"Grouped answer {name!r} has no finite numeric evidence")
        evidence_id = f"g{len(catalog)}"
        catalog.append({
            "id": evidence_id,
            "path": ["execution_result", *path, metric_column, f"{group_column}={group_id}"],
            "value": value,
        })
        selection[name] = {"source": evidence_id, "decimals": (precisions or {}).get(name)}
    return catalog, selection
