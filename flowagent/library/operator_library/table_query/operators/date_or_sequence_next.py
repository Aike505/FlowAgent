from typing import Dict, Optional

import pandas as pd

from flowagent.library.operator_library.table_query.operators.row_lookup import _filter_with_condition
from flowagent.library.operator_library.table_query.operators.sort_by import _sort_key


def _build_sort_key(series: pd.Series) -> pd.Series:
    sort_key = _sort_key(series)
    fallback = pd.Series(range(len(series)), index=series.index)
    if isinstance(sort_key, pd.Series):
        return sort_key.where(sort_key.notna(), fallback)
    return fallback


def execute(
    df: pd.DataFrame,
    order_col: str,
    match_condition: str,
    columns: Optional[list] = None,
    ascending: bool = True,
) -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("date_or_sequence_next requires an input DataFrame")
    if order_col not in df.columns:
        raise KeyError(f"Column not found: {order_col}")

    reference_rows = _filter_with_condition(df, match_condition)
    if reference_rows.empty:
        raise ValueError("date_or_sequence_next found no reference rows")

    reference_row = reference_rows.iloc[0]
    working = df.copy().reset_index().rename(columns={"index": "__orig_index__"})
    working["__sort_key__"] = _build_sort_key(working[order_col])
    sorted_df = working.sort_values(by="__sort_key__", ascending=ascending).reset_index(drop=True)

    ref_orig_index = int(reference_row.name)
    matching_positions = sorted_df.index[sorted_df["__orig_index__"] == ref_orig_index].tolist()
    if not matching_positions:
        raise ValueError("Reference row was not found in the sorted table")

    next_position = matching_positions[0] + 1
    if next_position >= len(sorted_df):
        raise IndexError("No next row exists after the matched row")

    result = sorted_df.iloc[[next_position]].drop(columns=["__orig_index__", "__sort_key__"]).reset_index(drop=True)
    if columns:
        missing = [column for column in columns if column not in result.columns]
        if missing:
            raise KeyError(f"Columns not found: {missing}")
        result = result[columns]
    return {"out_1": result}
