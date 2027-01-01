from __future__ import annotations

from typing import Dict

import pandas as pd


def execute(
    df: pd.DataFrame,
    col: str,
    quantile: float,
    new_col: str = "quantile_value",
    interpolation: str = "linear",
) -> Dict[str, pd.DataFrame]:
    """Compute one explicitly parameterized sample quantile."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("quantile_value requires a pandas DataFrame")
    if col not in df.columns:
        raise KeyError(f"quantile_value is missing column {col!r}")
    q = float(quantile)
    if not 0.0 <= q <= 1.0:
        raise ValueError("quantile must be in the closed interval [0, 1]")
    numeric = pd.to_numeric(df[col], errors="coerce").dropna()
    if numeric.empty:
        raise ValueError(f"quantile_value column {col!r} has no numeric values")
    value = numeric.quantile(q, interpolation=interpolation)
    return {"out_1": pd.DataFrame([{str(new_col): float(value)}])}
