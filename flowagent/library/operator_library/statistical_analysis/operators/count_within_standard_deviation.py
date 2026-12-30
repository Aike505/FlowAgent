from __future__ import annotations

from typing import Dict

import pandas as pd


def execute(
    df: pd.DataFrame,
    col: str,
    deviations: float = 1.0,
    ddof: int = 1,
    inclusive: bool = True,
    new_col: str = "count",
) -> Dict[str, pd.DataFrame]:
    """Count valid values within mean ± N standard deviations."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("count_within_standard_deviation requires a DataFrame")
    if col not in df.columns:
        raise KeyError(f"count_within_standard_deviation is missing column {col!r}")
    if float(deviations) < 0:
        raise ValueError("deviations must be non-negative")
    if int(ddof) < 0:
        raise ValueError("ddof must be non-negative")
    values = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(values) <= int(ddof):
        raise ValueError("not enough valid observations for the requested ddof")
    mean = float(values.mean())
    std = float(values.std(ddof=int(ddof)))
    lower = mean - float(deviations) * std
    upper = mean + float(deviations) * std
    mask = values.between(lower, upper, inclusive="both" if inclusive else "neither")
    result = pd.DataFrame(
        [
            {
                new_col: int(mask.sum()),
                "column": col,
                "mean": mean,
                "std": std,
                "deviations": float(deviations),
                "ddof": int(ddof),
                "inclusive": bool(inclusive),
            }
        ]
    )
    return {"out_1": result}
