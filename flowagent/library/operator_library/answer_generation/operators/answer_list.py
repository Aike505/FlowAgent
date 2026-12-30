from typing import Any, Dict

import pandas as pd


def execute(df: pd.DataFrame, col: str | None = None, unique: bool = False) -> Dict[str, Any]:
    if df is None:
        raise ValueError("answer_list requires an input DataFrame")

    target_col = col
    if target_col is None:
        if len(df.columns) != 1:
            raise ValueError("answer_list requires 'col' when the DataFrame has multiple columns")
        target_col = df.columns[0]

    if target_col not in df.columns:
        raise KeyError(f"Column not found: {target_col}")

    values = df[target_col].tolist()
    if unique:
        values = list(dict.fromkeys(values))
    return {"out_1": values}
