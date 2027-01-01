from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import zscore


def execute(
    df: pd.DataFrame,
    col: str,
    threshold: float = 3.0,
    zscore_col: str = "zscore",
) -> Dict[str, pd.DataFrame]:
    """Return rows whose population Z-score magnitude is strictly above a threshold."""
    if df is None:
        raise ValueError("detect_outliers_zscore requires an input DataFrame")
    if col not in df.columns:
        raise KeyError(f"Column not found: {col}")
    if float(threshold) < 0:
        raise ValueError("threshold must be non-negative")

    numeric = pd.to_numeric(df[col], errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        raise ValueError(f"Column has no numeric values: {col}")

    scores = pd.Series(
        zscore(valid.to_numpy(dtype=float), ddof=0, nan_policy="omit"),
        index=valid.index,
        dtype=float,
    ).replace([np.inf, -np.inf], np.nan)
    selected = scores.abs() > float(threshold)
    result = df.loc[scores.index[selected]].copy()
    result[str(zscore_col)] = scores.loc[selected]
    # The operator returns only detected rows, but the explicit boolean keeps
    # the evidence contract self-describing for downstream projections and
    # named exclusion artifacts.
    result["is_outlier"] = True
    return {"out_1": result.reset_index(drop=True)}
