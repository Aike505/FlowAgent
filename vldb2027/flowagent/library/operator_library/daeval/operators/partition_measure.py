import numpy as np
import pandas as pd


def execute(df: pd.DataFrame, col: str, new_col: str, mode: str, group_cols: list = None):
    if not new_col.strip() or new_col in df:
        raise ValueError("Expected a fresh output column")
    x = pd.to_numeric(df[col], errors="raise")
    keys = [df[c] for c in group_cols] if group_cols else np.zeros(len(df), dtype=int)
    parts = x.groupby(keys, dropna=False, observed=True, sort=False)
    if mode == "cumsum":
        result = parts.cumsum()
    elif mode == "rank":
        result = parts.rank(method="min", ascending=False)
    elif mode in ("share", "percent"):
        total = parts.transform("sum")
        result = x / total.mask(total.eq(0)) * (100 if mode == "percent" else 1)
    elif mode == "centered":
        result = x - parts.transform("mean")
    else:
        raise ValueError("Unsupported partition measure")
    return {"out_1": df.assign(**{new_col: result})}
