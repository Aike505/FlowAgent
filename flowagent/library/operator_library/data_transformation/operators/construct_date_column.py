from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


def execute(
    df: pd.DataFrame,
    into: str,
    year_col: str,
    month_col: str,
    day: int = 1,
    output_format: Optional[str] = "%d/%m/%Y",
) -> Dict[str, pd.DataFrame]:
    """Construct a calendar date from separate year/month columns."""
    if df is None:
        raise ValueError("construct_date_column requires an input DataFrame")
    missing = [name for name in (year_col, month_col) if name not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    if not 1 <= int(day) <= 31:
        raise ValueError("day must be between 1 and 31")
    values = pd.to_datetime(
        {
            "year": pd.to_numeric(df[year_col], errors="coerce"),
            "month": pd.to_numeric(df[month_col], errors="coerce"),
            "day": int(day),
        },
        errors="coerce",
    )
    result = df.copy()
    result[str(into)] = values.dt.strftime(str(output_format)) if output_format else values
    return {"out_1": result}
