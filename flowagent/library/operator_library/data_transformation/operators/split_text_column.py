from __future__ import annotations

from typing import Dict

import pandas as pd


def execute(
    df: pd.DataFrame,
    field: str,
    delimiter: str,
    left_into: str,
    right_into: str,
    strip: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Split text on the first delimiter while retaining all input columns."""
    if df is None:
        raise ValueError("split_text_column requires an input DataFrame")
    if field not in df.columns:
        raise KeyError(f"Column not found: {field}")
    if delimiter == "":
        raise ValueError("delimiter must be non-empty")
    parts = df[field].fillna("").astype(str).str.split(str(delimiter), n=1, expand=True)
    left = parts[0]
    right = parts[1] if parts.shape[1] > 1 else pd.Series("", index=df.index)
    if strip:
        left, right = left.str.strip(), right.str.strip()
    result = df.copy()
    result[str(left_into)] = left
    result[str(right_into)] = right
    return {"out_1": result}
