from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


_OPERATIONS = {
    "add": lambda left, right: left + right,
    "subtract": lambda left, right: left - right,
    "multiply": lambda left, right: left * right,
    "divide": lambda left, right: left / right.replace(0, np.nan),
}


def execute(
    df: pd.DataFrame,
    left_col: str,
    right_col: str,
    new_col: str,
    operation: str = "divide",
) -> Dict[str, pd.DataFrame]:
    """Create one numeric column from two existing numeric columns."""
    if df is None:
        raise ValueError("derive_numeric_column requires an input DataFrame")
    missing = [column for column in (left_col, right_col) if column not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    if not str(new_col).strip():
        raise ValueError("new_col must be non-empty")

    normalized_operation = str(operation).strip().lower()
    if normalized_operation not in _OPERATIONS:
        raise ValueError(f"Unsupported operation: {operation}; choose from {sorted(_OPERATIONS)}")

    left = pd.to_numeric(df[left_col], errors="coerce")
    right = pd.to_numeric(df[right_col], errors="coerce")
    result = df.copy()
    result[str(new_col)] = _OPERATIONS[normalized_operation](left, right).replace(
        [np.inf, -np.inf], np.nan
    )
    return {"out_1": result}
