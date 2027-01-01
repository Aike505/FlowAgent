from typing import Dict, Optional

import pandas as pd

from flowagent.library.operator_library.table_query.operators.sort_by import _sort_key


def execute(
    df: pd.DataFrame,
    order_col: str,
    window_size: int = 1,
    ascending: bool = True,
    columns: Optional[list] = None,
) -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("select_ordered_window requires an input DataFrame")
    if order_col not in df.columns:
        raise KeyError(f"Column not found: {order_col}")

    window_size = max(1, int(window_size))
    working = df.copy()
    working["__sort_key__"] = _sort_key(working[order_col])
    ordered = working.sort_values(by="__sort_key__", ascending=ascending).drop(columns=["__sort_key__"]).reset_index(drop=True)
    result = ordered.head(window_size)

    if columns:
        missing = [column for column in columns if column not in result.columns]
        if missing:
            raise KeyError(f"Columns not found: {missing}")
        result = result[columns]

    return {"out_1": result.reset_index(drop=True)}
