from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


def execute(
    df: pd.DataFrame,
    column: str,
    output_format: Optional[str] = "%Y-%m-%d",
    input_format: Optional[str] = None,
    errors: str = "coerce",
    into: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Parse one date column and optionally render it in a fixed format."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("parse_date_column requires a pandas DataFrame")
    if column not in df.columns:
        raise KeyError(f"Column not found: {column}")
    if errors not in {"raise", "coerce"}:
        raise ValueError("errors must be 'raise' or 'coerce'")
    parsed = pd.to_datetime(
        df[column],
        format=input_format,
        errors=errors,
    )
    result = df.copy()
    result[into or column] = (
        parsed.dt.strftime(output_format) if output_format else parsed
    )
    return {"out_1": result}
