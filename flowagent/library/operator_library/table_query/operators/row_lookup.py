from typing import Dict, Optional

import pandas as pd

from flowagent.library.operator_library.table_query.operators.filter_rows import _filter_with_condition


def execute(
    df: pd.DataFrame,
    condition: Optional[str] = None,
    row_index: int = 0,
    columns: Optional[list] = None,
) -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("row_lookup requires an input DataFrame")

    row_index = int(row_index)
    if condition is not None:
        matched = _filter_with_condition(df, condition)
        if matched.empty:
            raise ValueError("row_lookup found no matching rows")
    else:
        matched = df

    total_rows = len(matched)
    if not (-total_rows <= row_index < total_rows):
        raise IndexError(
            f"row_index {row_index} is out of bounds for DataFrame with {total_rows} rows. "
            f"Valid range: [{-total_rows}, {total_rows - 1}]"
        )

    result = matched.iloc[[row_index]].reset_index(drop=True)
    if columns:
        missing = [column for column in columns if column not in result.columns]
        if missing:
            raise KeyError(f"Columns not found: {missing}")
        result = result[columns]
    return {"out_1": result}
