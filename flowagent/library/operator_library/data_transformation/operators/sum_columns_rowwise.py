from __future__ import annotations

from typing import Dict

import pandas as pd

from flowagent.utils.numeric_parsing import to_numeric_series


def execute(
    df: pd.DataFrame,
    columns: list[str],
    new_col: str = "total",
) -> Dict[str, pd.DataFrame]:
    """Add a row-wise sum column while preserving every input row and field."""
    if df is None:
        raise ValueError("sum_columns_rowwise requires an input DataFrame")
    if not columns:
        raise ValueError("columns must contain at least one source column")
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")

    result = df.copy()
    numeric = pd.concat(
        [to_numeric_series(result[column]).rename(column) for column in columns],
        axis=1,
    )
    result[new_col] = numeric.sum(axis=1, skipna=True)
    return {"out_1": result}
