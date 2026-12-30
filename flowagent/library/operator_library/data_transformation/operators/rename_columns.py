from __future__ import annotations

from typing import Dict, Mapping

import pandas as pd


def execute(df: pd.DataFrame, mapping: Mapping[str, str]) -> Dict[str, pd.DataFrame]:
    """Rename existing columns without changing rows or unrelated fields."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("rename_columns requires a pandas DataFrame")
    normalized = {
        str(source): str(target)
        for source, target in dict(mapping or {}).items()
        if str(source) and str(target) and str(source) != str(target)
    }
    missing = sorted(source for source in normalized if source not in df.columns)
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    collisions = sorted(
        target
        for source, target in normalized.items()
        if target in df.columns and target != source
    )
    if collisions:
        raise ValueError(f"Rename targets already exist: {collisions}")
    return {"out_1": df.rename(columns=normalized).copy()}
