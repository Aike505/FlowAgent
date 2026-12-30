from __future__ import annotations

from typing import Dict

import pandas as pd
from flowagent.utils.data_utils import numeric_with_verified_intervals


def execute(
    df: pd.DataFrame,
    col: str,
    fraction: float,
    largest: bool = True,
    include_ties: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Keep a top/bottom fraction using a quantile boundary."""
    if df is None:
        raise ValueError("filter_top_fraction requires an input DataFrame")
    if col not in df.columns:
        raise KeyError(f"Column not found: {col}")
    fraction = float(fraction)
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    numeric = numeric_with_verified_intervals(df, col, errors="coerce")
    if largest:
        boundary = numeric.quantile(1.0 - fraction, interpolation="linear")
        mask = numeric.ge(boundary) if include_ties else numeric.gt(boundary)
    else:
        boundary = numeric.quantile(fraction, interpolation="linear")
        mask = numeric.le(boundary) if include_ties else numeric.lt(boundary)
    return {"out_1": df.loc[mask.fillna(False)].copy().reset_index(drop=True)}
