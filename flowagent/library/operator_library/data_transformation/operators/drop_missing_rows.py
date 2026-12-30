from __future__ import annotations

from typing import Dict, Optional, Sequence

import pandas as pd


def execute(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """Drop rows containing missing values in selected columns (or all columns)."""
    if df is None:
        raise ValueError("drop_missing_rows requires an input DataFrame")

    subset = list(columns) if columns else None
    if subset:
        missing = [column for column in subset if column not in df.columns]
        if missing:
            raise KeyError(f"Columns not found: {missing}")

    return {"out_1": df.dropna(subset=subset).reset_index(drop=True)}
