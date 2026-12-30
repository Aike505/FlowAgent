from __future__ import annotations

from typing import Any, Dict

import pandas as pd
from pandas.api.types import is_numeric_dtype


def execute(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: Any = None,
    left_on: Any = None,
    right_on: Any = None,
    how: str = "inner",
    suffixes: Any = None,
) -> Dict[str, pd.DataFrame]:
    """Join two table artifacts without mutating either input."""
    if not isinstance(left, pd.DataFrame) or not isinstance(right, pd.DataFrame):
        raise TypeError("join_tables requires pandas DataFrame left and right inputs")
    if how not in {"inner", "left", "right", "outer"}:
        raise ValueError("join_tables.how must be inner, left, right, or outer")
    if on is None and (left_on is None or right_on is None):
        raise ValueError("join_tables requires on or both left_on and right_on")
    left_keys = _as_columns(on if on is not None else left_on)
    right_keys = _as_columns(on if on is not None else right_on)
    _require_columns(left, left_keys, "left")
    _require_columns(right, right_keys, "right")
    for left_key, right_key in zip(left_keys, right_keys):
        left_dtype = left[left_key].dtype
        right_dtype = right[right_key].dtype
        compatible = left_dtype == right_dtype or (
            is_numeric_dtype(left_dtype) and is_numeric_dtype(right_dtype)
        )
        if not compatible:
            raise TypeError(
                f"join key type mismatch: {left_key}={left_dtype}, "
                f"{right_key}={right_dtype}"
            )
    effective_suffixes = tuple(suffixes) if suffixes is not None else ("_x", "_y")
    if len(effective_suffixes) != 2:
        raise ValueError("join_tables.suffixes must contain exactly two values")
    result = pd.merge(
        left.copy(),
        right.copy(),
        how=how,
        on=on,
        left_on=left_on,
        right_on=right_on,
        suffixes=effective_suffixes,
        sort=False,
    )
    return {"out_1": result}


def _as_columns(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)) and value:
        return [str(item) for item in value]
    raise ValueError("join key must be a column name or a non-empty list")


def _require_columns(df: pd.DataFrame, columns: list[str], side: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"join_tables {side} input is missing key columns: {missing}")
