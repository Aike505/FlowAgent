from __future__ import annotations

from typing import Dict

import pandas as pd


def execute(
    left: pd.DataFrame,
    right: pd.DataFrame,
    join: str = "outer",
    ignore_index: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Vertically union two table artifacts without mutating either input."""
    if not isinstance(left, pd.DataFrame) or not isinstance(right, pd.DataFrame):
        raise TypeError("union_tables requires pandas DataFrame left and right inputs")
    if join not in {"outer", "inner"}:
        raise ValueError("union_tables.join must be outer or inner")
    result = pd.concat(
        [left.copy(), right.copy()],
        axis=0,
        join=join,
        ignore_index=bool(ignore_index),
        sort=False,
    )
    return {"out_1": result}
