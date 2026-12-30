from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


def execute(
    df: pd.DataFrame,
    start_col: str,
    end_col: str,
    into: str,
    only_when_col: Optional[str] = None,
    only_when_value: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Compute whole calendar-month difference while ignoring day-of-month."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("date_month_difference requires a pandas DataFrame")
    missing = [name for name in (start_col, end_col) if name not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    if only_when_col and only_when_col not in df.columns:
        raise KeyError(f"Column not found: {only_when_col}")
    start = pd.to_datetime(df[start_col], errors="coerce")
    end = pd.to_datetime(df[end_col], errors="coerce")
    months = (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month)
    months = months.astype("Float64")
    if only_when_col:
        mask = df[only_when_col].astype(str).eq(str(only_when_value))
        months = months.where(mask)
    result = df.copy()
    result[str(into)] = months
    return {"out_1": result}
