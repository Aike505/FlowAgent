from __future__ import annotations

from typing import Dict

import pandas as pd


def execute(
    df: pd.DataFrame,
    col: str,
    multiplier: float = 1.5,
    drop_missing: bool = True,
    group_cols: list[str] | None = None,
) -> Dict[str, pd.DataFrame]:
    """Remove rows outside the inclusive IQR bounds for one numeric column."""
    if df is None:
        raise ValueError("filter_outliers_iqr requires an input DataFrame")
    if col not in df.columns:
        raise KeyError(f"Column not found: {col}")
    if float(multiplier) < 0:
        raise ValueError("multiplier must be non-negative")

    numeric = pd.to_numeric(df[col], errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        raise ValueError(f"Column has no numeric values: {col}")
    if group_cols:
        groups = numeric.groupby([df[key] for key in group_cols], dropna=False)
        q1 = groups.transform(lambda values: values.quantile(0.25))
        q3 = groups.transform(lambda values: values.quantile(0.75))
    else:
        q1 = valid.quantile(0.25)
        q3 = valid.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - float(multiplier) * iqr
    upper = q3 + float(multiplier) * iqr
    keep = numeric.between(lower, upper, inclusive="both")
    if not drop_missing:
        keep = keep | numeric.isna()
    return {"out_1": df.loc[keep].reset_index(drop=True)}
