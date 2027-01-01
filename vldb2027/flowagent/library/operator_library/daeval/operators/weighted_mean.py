import numpy as np
import pandas as pd


def execute(df: pd.DataFrame, col: str, weight_col: str, group_cols: list = None):
    keys = group_cols or []
    if "weighted_mean" in keys or len(set(keys)) != len(keys):
        raise ValueError("Invalid group labels")
    x = pd.to_numeric(df[col], errors="raise")
    w = pd.to_numeric(df[weight_col], errors="raise").where(x.notna())
    if keys:
        by = [df[k] for k in keys]
        num = (x*w).groupby(by, observed=True, dropna=False).sum(min_count=1)
        den = w.groupby(by, observed=True, dropna=False).sum(min_count=1)
        result = (num / den.mask(den.eq(0))).rename("weighted_mean").reset_index()
    else:
        total = w.sum()
        result = pd.DataFrame({"weighted_mean": [(x*w).sum()/total if total else np.nan]})
    return {"out_1": result}
