from typing import Dict

import pandas as pd


def execute(df: pd.DataFrame, row_index: int) -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("select_rows requires an input DataFrame")
    if df.empty:
        raise ValueError("Cannot select a row from an empty DataFrame")

    row_index = int(row_index)
    total_rows = len(df)
    if not (-total_rows <= row_index < total_rows):
        raise IndexError(
            f"row_index {row_index} is out of bounds for DataFrame with {total_rows} rows. "
            f"Valid range: [{-total_rows}, {total_rows - 1}]"
        )

    return {"out_1": df.iloc[[row_index]].reset_index(drop=True)}
