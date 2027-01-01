from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def execute(
    df: pd.DataFrame,
    source_col: str,
    new_col: str,
    cut_points: List[float],
    labels: List[str],
    closed: str = "right",
    lower_bound: Optional[float] = None,
) -> Dict[str, pd.DataFrame]:
    """Bucket a numeric column using explicitly left/right-closed intervals.

    For cut_points=[13, 20, 60], closed="left" assigns boundary values
    to the interval beginning at that value: [-inf, 13), [13, 20),
    [20, 60), and [60, inf). closed="right" assigns them to the
    interval ending at that value: (-inf, 13], (13, 20], (20, 60],
    and (60, inf). The default remains "right".
    """
    if df is None:
        raise ValueError("bucketize_numeric_column requires an input DataFrame")
    if source_col not in df.columns:
        raise KeyError(f"Column not found: {source_col}")
    if not str(new_col).strip():
        raise ValueError("new_col must be non-empty")

    normalized_points = [float(point) for point in cut_points]
    if normalized_points != sorted(normalized_points) or len(set(normalized_points)) != len(normalized_points):
        raise ValueError("cut_points must be unique and strictly increasing")
    if len(labels) != len(normalized_points) + 1:
        raise ValueError("labels must contain exactly len(cut_points) + 1 values")

    closure = str(closed).strip().lower()
    if closure not in {"left", "right"}:
        raise ValueError("closed must be either 'left' or 'right'")
    numeric = pd.to_numeric(df[source_col], errors="coerce")
    bins = [-np.inf, *normalized_points, np.inf]
    result = df.copy()
    result[str(new_col)] = pd.cut(
        numeric,
        bins=bins,
        labels=[str(label) for label in labels],
        right=closure == "right",
        include_lowest=True,
        ordered=True,
    )
    if lower_bound is not None:
        result.loc[numeric < float(lower_bound), str(new_col)] = pd.NA
    return {"out_1": result}
