from __future__ import annotations

from typing import Dict

import pandas as pd


def execute(
    df: pd.DataFrame,
    start_col: str,
    event_col: str,
    into: str,
    missing_label: str,
    before_label: str,
    on_or_after_label: str,
) -> Dict[str, pd.DataFrame]:
    """Classify rows from a nullable event date relative to a start date."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("classify_date_status requires a pandas DataFrame")
    missing = [name for name in (start_col, event_col) if name not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    start = pd.to_datetime(df[start_col], errors="coerce")
    event = pd.to_datetime(df[event_col], errors="coerce")
    status = pd.Series(missing_label, index=df.index, dtype="object")
    present = event.notna()
    status.loc[present & (event < start)] = before_label
    status.loc[present & ~(event < start)] = on_or_after_label
    result = df.copy()
    result[str(into)] = status
    return {"out_1": result}
