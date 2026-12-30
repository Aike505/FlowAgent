from __future__ import annotations

from typing import Dict, List

import pandas as pd


def execute(
    df: pd.DataFrame,
    group_cols: List[str],
    sort_col: str,
    into: str = "rank",
    ascending: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Add a dense integer rank independently within each group."""
    if df is None:
        raise ValueError("dense_rank_within_groups requires an input DataFrame")
    missing = [name for name in [*group_cols, sort_col] if name not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    result = df.copy()
    values = pd.to_numeric(result[sort_col], errors="coerce")
    result[str(into)] = (
        values.groupby([result[name] for name in group_cols], dropna=False)
        .rank(method="dense", ascending=bool(ascending), na_option="bottom")
        .astype("Int64")
    )
    return {"out_1": result}
