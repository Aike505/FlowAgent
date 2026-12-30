from typing import Any, Dict

import pandas as pd


def execute(
    left: Any,
    right: Any,
    left_label: str | None = None,
    right_label: str | None = None,
    label_col: str = "branch",
) -> Dict[str, pd.DataFrame]:
    left_df = _to_dataframe(left)
    right_df = _to_dataframe(right)

    left_frame = left_df.copy()
    right_frame = right_df.copy()

    left_frame[label_col] = left_label or "left"
    right_frame[label_col] = right_label or "right"

    result = pd.concat([left_frame, right_frame], ignore_index=True, sort=False)
    return {"out_1": result}


def _to_dataframe(value: Any) -> pd.DataFrame:
    if isinstance(value, dict):
        value = value.get("out_1")

    if isinstance(value, pd.DataFrame):
        return value.reset_index(drop=True)

    return pd.DataFrame({"value": [value]})
