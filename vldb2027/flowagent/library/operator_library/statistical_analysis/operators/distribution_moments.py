from __future__ import annotations

from typing import Dict

import pandas as pd
import numpy as np
from scipy import stats


def execute(
    df: pd.DataFrame,
    col: str,
    bias: bool = True,
    fisher: bool = True,
    nan_policy: str = "omit",
) -> Dict[str, pd.DataFrame]:
    """Compute SciPy skewness and kurtosis with frozen, traceable semantics."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("distribution_moments requires a pandas DataFrame")
    if col not in df.columns:
        raise KeyError(f"distribution_moments is missing column {col!r}")
    if nan_policy not in {"omit", "propagate", "raise"}:
        raise ValueError("nan_policy must be omit, propagate, or raise")
    values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    # 单个上游偏度结果不是原始样本；拒绝返回 NaN 后让回答模块猜测结论。
    if np.isfinite(values).sum() < 3:
        raise ValueError("distribution_moments requires at least three finite observations")
    skew = stats.skew(values, bias=bool(bias), nan_policy=nan_policy)
    kurtosis = stats.kurtosis(
        values,
        fisher=bool(fisher),
        bias=bool(bias),
        nan_policy=nan_policy,
    )
    if (not np.isfinite(skew) or not np.isfinite(kurtosis)) and not (
            nan_policy == "propagate" and np.isnan(values).any()):
        raise ValueError("distribution_moments produced undefined moments")
    result = pd.DataFrame(
        [
            {
                "skew": float(skew),
                "kurtosis": float(kurtosis),
                "backend": "scipy.stats",
                "bias": bool(bias),
                "fisher": bool(fisher),
                "nan_policy": nan_policy,
            }
        ]
    )
    return {"out_1": result}
