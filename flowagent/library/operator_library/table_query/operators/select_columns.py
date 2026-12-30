from typing import Dict

import pandas as pd


def execute(df: pd.DataFrame, fields: list) -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("select_columns requires an input DataFrame")
    if not fields:
        raise ValueError("select_columns requires at least one field")

    missing = [field for field in fields if field not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in DataFrame: {missing}")

    return {"out_1": df[fields].copy()}
