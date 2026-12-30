"""Explicit whole-table scaling for analysis; not a train/test preprocessing fit."""
from __future__ import annotations

import numpy as np
import pandas as pd


def execute(df: pd.DataFrame, columns: list, method: str = "minmax", ddof: int = 0) -> dict:
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("columns must be nonempty and unique")
    if method not in {"minmax", "standard", "maxabs"}:
        raise ValueError("method must be minmax, standard, or maxabs")
    if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
        raise ValueError("ddof must be a nonnegative integer")
    missing = set(columns) - set(df.columns)
    if missing:
        raise KeyError(f"Columns not found: {sorted(missing)}")
    result = df.copy(deep=True)
    for column in columns:
        series = pd.to_numeric(df[column], errors="raise").astype(float)
        if np.isinf(series.dropna()).any():
            raise ValueError(f"Non-finite values in {column}")
        if method == "minmax":
            offset, scale = series.min(), series.max() - series.min()
        elif method == "standard":
            offset, scale = series.mean(), series.std(ddof=ddof)
        else:
            offset, scale = 0.0, series.abs().max()
        # Constant observed columns map to zero; missing values stay missing.
        result[column] = (series - offset) / (1.0 if scale == 0 else scale)
    return {"out_1": result}
