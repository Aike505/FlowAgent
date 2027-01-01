from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd


def execute(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    strategy: str = "mean",
    value: Any = None,
) -> Dict[str, pd.DataFrame]:
    """Fill missing cells with a registered deterministic strategy."""
    if df is None:
        raise ValueError("fill_missing_values requires an input DataFrame")
    result = df.copy()
    selected = list(columns) if columns else list(result.columns)
    missing = [name for name in selected if name not in result.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    normalized = str(strategy).strip().lower()
    if normalized not in {"mean", "median", "mode", "constant"}:
        raise ValueError("strategy must be mean, median, mode, or constant")
    for name in selected:
        if normalized in {"mean", "median"}:
            numeric = pd.to_numeric(result[name], errors="coerce")
            fill = numeric.mean() if normalized == "mean" else numeric.median()
            result[name] = numeric.fillna(fill)
        elif normalized == "mode":
            modes = result[name].dropna().mode()
            result[name] = result[name].fillna(modes.iloc[0] if not modes.empty else value)
        else:
            result[name] = result[name].fillna(value)
    return {"out_1": result}
