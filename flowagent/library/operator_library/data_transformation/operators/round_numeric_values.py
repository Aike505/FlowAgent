from __future__ import annotations

from typing import Dict, Optional, Sequence

import pandas as pd


def execute(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    decimals: int = 2,
) -> Dict[str, pd.DataFrame]:
    """Round selected numeric columns while preserving the table shape and metadata."""
    if df is None:
        raise ValueError("round_numeric_values requires an input DataFrame")
    if int(decimals) < 0:
        raise ValueError("decimals must be non-negative")

    result = df.copy()
    selected = list(columns) if columns else list(result.select_dtypes(include="number").columns)
    missing = [column for column in selected if column not in result.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")

    for column in selected:
        numeric = pd.to_numeric(result[column], errors="coerce")
        if numeric.notna().any():
            result[column] = numeric.round(int(decimals))
    return {"out_1": result}
