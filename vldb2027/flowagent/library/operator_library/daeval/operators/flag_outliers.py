import numpy as np
import pandas as pd


def execute(df: pd.DataFrame, col: str, method: str, threshold: float, new_col: str = 'is_outlier'):
    if not new_col.strip() or new_col in df or not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Expected fresh column and finite nonnegative threshold")
    x = pd.to_numeric(df[col], errors="raise").astype(float)
    x = x.where(np.isfinite(x))
    if method == "zscore":
        flag = (x - x.mean()).abs() > threshold * x.std(ddof=0)
    elif method == "iqr":
        lo, hi = x.quantile([.25, .75])
        margin = threshold * (hi - lo)
        flag = ~x.between(lo - margin, hi + margin)
    else:
        raise ValueError("Expected iqr or zscore")
    return {"out_1": df.assign(**{new_col: flag.astype("boolean").mask(x.isna())})}
