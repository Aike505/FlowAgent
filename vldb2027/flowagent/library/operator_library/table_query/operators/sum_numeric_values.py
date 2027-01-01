from typing import Dict, Iterable

import pandas as pd

from flowagent.utils.numeric_parsing import is_numeric_like_series, to_numeric_series


def _to_numeric_series(series: pd.Series) -> pd.Series:
    return to_numeric_series(series)


def _normalize_total(value: float):
    if float(value).is_integer():
        return int(value)
    return float(value)


def _sum_columns(df: pd.DataFrame, columns: Iterable[str]) -> float:
    missing = [column for column in columns if column not in df.columns]
    existing = [column for column in columns if column in df.columns]
    if missing and not existing:
        raise KeyError(f"Columns not found: {missing}")

    total = 0.0
    for column in existing:
        total += _to_numeric_series(df[column]).sum(skipna=True)
    return total


def _resolve_candidate_columns(df: pd.DataFrame, requested: list[str]) -> list[str]:
    resolved = [column for column in requested if column in df.columns and is_numeric_like_series(df[column], threshold=0.25)]
    if resolved:
        return resolved
    return [column for column in requested if column in df.columns]


def execute(
    df: pd.DataFrame,
    col: str | None = None,
    columns: list[str] | None = None,
    new_col: str = "total",
) -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("sum_numeric_values requires an input DataFrame")
    if df.empty:
        return {"out_1": pd.DataFrame({new_col: [0]})}

    if columns:
        total = _sum_columns(df, _resolve_candidate_columns(df, columns))
    elif col:
        total = _sum_columns(df, _resolve_candidate_columns(df, [col]))
    else:
        numeric_like_columns = [column for column in df.columns if is_numeric_like_series(df[column], threshold=0.25)]
        if not numeric_like_columns:
            raise ValueError("sum_numeric_values could not find any numeric-like columns to sum")
        total = _sum_columns(df, numeric_like_columns)

    return {"out_1": pd.DataFrame({new_col: [_normalize_total(total)]})}
