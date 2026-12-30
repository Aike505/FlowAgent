"""Explicit, row-preserving type conversion; no implicit imputation or encoding."""
from __future__ import annotations

import warnings

import pandas as pd
from flowagent.utils.data_utils import numeric_with_verified_intervals


def execute(df: pd.DataFrame, mapping: dict, errors: str = "raise") -> dict:
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("mapping must declare at least one column and dtype")
    if errors not in {"raise", "coerce"}:
        raise ValueError("errors must be raise or coerce")
    missing = set(mapping) - set(df.columns)
    if missing:
        raise KeyError(f"Columns not found: {sorted(missing)}")
    result = df.copy(deep=True)
    for column, dtype in mapping.items():
        if dtype in {"Int64", "Float64", "float64", "int64"}:
            converted = numeric_with_verified_intervals(result, column, errors=errors)
            # coerce 可能把非空文本转成缺失值；保留转换行为，同时留下丢数证据。
            lost = int((result[column].notna() & converted.isna()).sum())
            if lost:
                warnings.warn(f"Column {column!r}: numeric conversion coerced {lost} non-null values to missing", RuntimeWarning, stacklevel=2)
            result[column] = converted.astype(dtype)
        elif dtype in {"string", "category", "boolean"}:
            result[column] = result[column].astype(dtype)
        else:
            raise ValueError(f"Unsupported explicit dtype: {dtype}")
    return {"out_1": result}
