import math
import pandas as pd


def execute(left: pd.DataFrame, right: pd.DataFrame, left_col: str, right_col: str):
    if len(left) != 1 or len(right) != 1:
        raise ValueError("Scalar comparison requires exactly one row in each artifact")
    a, b = float(left[left_col].iloc[0]), float(right[right_col].iloc[0])
    if not math.isfinite(a) or not math.isfinite(b):
        raise ValueError("Scalar comparison requires finite numeric evidence")
    return {"out_1": pd.DataFrame([{"left_value": a, "right_value": b, "difference": a-b,
        "relation": "higher" if a > b else "lower" if a < b else "equal"}])}
