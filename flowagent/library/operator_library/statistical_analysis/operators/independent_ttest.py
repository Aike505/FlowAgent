from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


def _numeric_sample(df: pd.DataFrame, column: Optional[str], label: str) -> pd.Series:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"independent_ttest.{label} must be a pandas DataFrame")
    if column is None:
        numeric = list(df.select_dtypes(include="number").columns)
        if len(numeric) != 1:
            raise ValueError(
                f"independent_ttest.{label} requires an explicit column when the "
                f"table does not contain exactly one numeric field; candidates={numeric}"
            )
        column = str(numeric[0])
    if column not in df.columns:
        raise KeyError(f"independent_ttest.{label} is missing column {column!r}")
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(values) < 2:
        raise ValueError(
            f"independent_ttest.{label} requires at least two valid observations"
        )
    return values


def execute(
    sample_a: pd.DataFrame,
    sample_b: pd.DataFrame,
    col_a: Optional[str] = None,
    col_b: Optional[str] = None,
    alpha: float = 0.05,
    equal_var: bool = False,
    alternative: str = "two-sided",
    nan_policy: str = "omit",
) -> Dict[str, pd.DataFrame]:
    """Run a reproducible independent two-sample t-test.

    The V1.3 default is Welch's t-test (``equal_var=False``).  Missing values
    are removed before the call and the full-precision statistic/p-value are
    retained; answer formatting is deliberately left to AnswerBinding.
    """
    if not 0 < float(alpha) < 1:
        raise ValueError("independent_ttest.alpha must be between 0 and 1")
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError(
            "independent_ttest.alternative must be two-sided, less, or greater"
        )
    if nan_policy != "omit":
        raise ValueError("independent_ttest V1.3 fixes nan_policy='omit'")
    a = _numeric_sample(sample_a, col_a, "sample_a")
    b = _numeric_sample(sample_b, col_b, "sample_b")

    from scipy import stats

    statistic, p_value = stats.ttest_ind(
        a.to_numpy(),
        b.to_numpy(),
        equal_var=bool(equal_var),
        nan_policy=nan_policy,
        alternative=alternative,
    )
    p_value = float(p_value)
    result = pd.DataFrame(
        [
            {
                "test": "welch_independent_ttest"
                if not equal_var
                else "student_independent_ttest",
                "statistic": float(statistic),
                "p_value": p_value,
                "alpha": float(alpha),
                "significance": "significant"
                if p_value < float(alpha)
                else "not significant",
                "n_a": int(len(a)),
                "n_b": int(len(b)),
                "equal_var": bool(equal_var),
                "alternative": alternative,
                "nan_policy": nan_policy,
            }
        ]
    )
    return {"out_1": result}
