from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def execute(
    df: pd.DataFrame,
    columns: List[str],
    multiple: float,
    output_columns: Optional[List[str]] = None,
    as_integer: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Round numeric values to a multiple with halves toward positive infinity."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("round_to_multiple requires a pandas DataFrame")
    if not columns:
        raise ValueError("columns must not be empty")
    if float(multiple) <= 0:
        raise ValueError("multiple must be positive")
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    targets = list(output_columns) if output_columns is not None else list(columns)
    if len(targets) != len(columns):
        raise ValueError("output_columns must align one-to-one with columns")
    result = df.copy()
    scale = float(multiple)
    for source, target in zip(columns, targets):
        numeric = pd.to_numeric(result[source], errors="coerce")
        rounded = np.floor(numeric / scale + 0.5) * scale
        if as_integer and rounded.notna().all():
            rounded = rounded.astype("int64")
        result[target] = rounded
    return {"out_1": result}
