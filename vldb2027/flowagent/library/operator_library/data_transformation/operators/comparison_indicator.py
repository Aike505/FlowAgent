from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


def execute(
    df: pd.DataFrame,
    left_col: str,
    new_col: str,
    operator: str = "lt",
    right_col: Optional[str] = None,
    right_value: Optional[float] = None,
    right_multiplier: float = 1.0,
) -> Dict[str, pd.DataFrame]:
    """Create an integer 0/1 indicator from a scalar or column comparison."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("comparison_indicator requires a pandas DataFrame")
    if left_col not in df.columns:
        raise KeyError(f"Column not found: {left_col}")
    if (right_col is None) == (right_value is None):
        raise ValueError("Provide exactly one of right_col or right_value")
    if right_col is not None and right_col not in df.columns:
        raise KeyError(f"Column not found: {right_col}")

    left = pd.to_numeric(df[left_col], errors="coerce")
    right = (
        pd.to_numeric(df[right_col], errors="coerce") * float(right_multiplier)
        if right_col is not None
        else float(right_value)
    )
    comparisons = {
        "lt": left < right,
        "le": left <= right,
        "gt": left > right,
        "ge": left >= right,
        "eq": left == right,
        "ne": left != right,
    }
    normalized = str(operator).strip().lower()
    if normalized not in comparisons:
        raise ValueError(f"Unsupported comparison operator: {operator}")
    result = df.copy()
    result[str(new_col)] = comparisons[normalized].fillna(False).astype("int64")
    return {"out_1": result}
