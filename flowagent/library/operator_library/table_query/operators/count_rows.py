from typing import Dict

import pandas as pd


def execute(df: pd.DataFrame, new_col: str = "count") -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("count_rows requires an input DataFrame")
    return {"out_1": pd.DataFrame({new_col: [len(df)]})}
