from typing import Any, Dict

import pandas as pd
import numpy as np


def _normalize_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def execute(df: pd.DataFrame, col: str | None = None, row_index: int = 0) -> Dict[str, Any]:
    if df is None:
        raise ValueError("answer_value requires an input DataFrame")
    if df.empty:
        raise ValueError("answer_value cannot read from an empty DataFrame")

    target_col = col
    if target_col is None:
        if len(df.columns) != 1:
            raise ValueError("answer_value requires 'col' when the DataFrame has multiple columns")
        target_col = df.columns[0]

    if target_col not in df.columns:
        raise KeyError(f"Column not found: {target_col}")

    row_index = int(row_index)
    if not (-len(df) <= row_index < len(df)):
        raise IndexError(f"row_index {row_index} is out of bounds for DataFrame with {len(df)} rows")

    return {"out_1": _normalize_scalar(df.iloc[row_index][target_col])}
