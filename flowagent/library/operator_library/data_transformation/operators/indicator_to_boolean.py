from __future__ import annotations

from typing import Dict

import pandas as pd


def execute(
    df: pd.DataFrame,
    source_col: str,
    new_col: str,
) -> Dict[str, pd.DataFrame]:
    """Convert a conventional 1/0 indicator into a real boolean column."""
    if df is None:
        raise ValueError("indicator_to_boolean requires an input DataFrame")
    if source_col not in df.columns:
        raise KeyError(f"Column not found: {source_col}")
    values = pd.to_numeric(df[source_col], errors="coerce")
    if (df[source_col].notna() & values.isna()).any():
        raise ValueError(f"Indicator column is not numeric: {source_col}")
    result = df.copy()
    result[str(new_col)] = values.fillna(0).ne(0).astype(bool)
    return {"out_1": result}
