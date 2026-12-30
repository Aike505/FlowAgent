from typing import Any

import pandas as pd

from flowagent.utils.numeric_parsing import is_numeric_like_series, normalize_numeric_text, to_numeric_series


def infer_measure_columns(df: pd.DataFrame, *, threshold: float = 0.5) -> list[str]:
    if df is None or df.empty:
        return []
    return [column for column in df.columns if is_numeric_like_series(df[column], threshold=threshold)]


def infer_dimension_columns(df: pd.DataFrame, *, threshold: float = 0.5) -> list[str]:
    if df is None or df.empty:
        return []
    measures = set(infer_measure_columns(df, threshold=threshold))
    return [column for column in df.columns if column not in measures]


def infer_primary_entity_column(df: pd.DataFrame) -> str | None:
    if df is None or df.empty:
        return None

    candidates = infer_dimension_columns(df)
    if not candidates:
        return None

    best_column = None
    best_score = None
    for column in candidates:
        series = df[column].astype(str).map(normalize_numeric_text)
        non_empty = series[series != ""]
        if non_empty.empty:
            continue
        uniqueness = float(non_empty.nunique()) / max(1, len(non_empty))
        avg_len = float(non_empty.map(len).mean())
        score = (uniqueness, avg_len)
        if best_score is None or score > best_score:
            best_column = column
            best_score = score
    return best_column


def is_wide_measure_table(df: pd.DataFrame) -> bool:
    if df is None or df.empty or len(df.columns) < 3:
        return False
    measure_cols = infer_measure_columns(df)
    dimension_cols = infer_dimension_columns(df)
    return len(measure_cols) >= 2 and len(dimension_cols) >= 1


def flatten_row_values(row: dict[str, Any]) -> set[str]:
    values = set()
    for value in row.values():
        text = normalize_numeric_text(value).lower()
        if text:
            values.add(text)
    return values


def row_supports_literals(row: dict[str, Any], literals: list[str]) -> bool:
    if not literals:
        return False
    values = flatten_row_values(row)
    return all(any(literal in value or value in literal for value in values) for literal in literals)


def extract_measure_value_map(df: pd.DataFrame) -> dict[str, float]:
    result: dict[str, float] = {}
    if df is None or df.empty:
        return result
    for column in infer_measure_columns(df):
        numeric = to_numeric_series(df[column]).dropna()
        if not numeric.empty:
            result[column] = float(numeric.iloc[0]) if len(numeric) == 1 else float(numeric.sum())
    return result
