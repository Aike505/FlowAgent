"""Full-precision hypothesis tests with explicit estimands and paired rows."""
from __future__ import annotations

import math
import pandas as pd
from scipy import stats as st


def _num(df, col):
    if col not in df.columns:
        raise KeyError(f"Column not found: {col}")
    series = pd.to_numeric(df[col], errors="coerce").dropna()
    if series.empty or not series.map(math.isfinite).all():
        raise ValueError(f"No finite numeric sample in {col}")
    return series


def execute(df: pd.DataFrame, test: str = "normality", col: str | None = None,
            col2: str | None = None, alpha: float = 0.05, round_to: int | None = None,
            normal_label: str = "yes", abnormal_label: str = "no",
            relationship_threshold: float = 0.5, ks_standardize: bool = False) -> dict:
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    if not 0 <= relationship_threshold <= 1:
        raise ValueError("relationship_threshold must lie between 0 and 1")
    test = str(test).lower()
    sample = _num(df, col)
    if test in {"normality", "shapiro", "shapiro_wilk", "ks", "kolmogorov_smirnov", "anderson_darling"}:
        if len(sample) < 3:
            raise ValueError("Normality tests require at least three observations")
        if test in {"normality", "shapiro", "shapiro_wilk"}:
            stat, p = st.shapiro(sample.to_numpy())
            test = "shapiro_wilk"
        elif test in {"ks", "kolmogorov_smirnov"}:
            if ks_standardize:
                scale = sample.std(ddof=0)
                if not scale > 0:
                    raise ValueError("Cannot standardize a constant sample")
                sample = (sample - sample.mean()) / scale
            # Explicitly compare to N(0,1). Fitted-normal KS needs a different calibration.
            stat, p = st.kstest(sample.to_numpy(), "norm")
            test = "kolmogorov_smirnov"
        else:
            from statsmodels.stats.diagnostic import normal_ad
            stat, p = normal_ad(sample.to_numpy())
        out = {"test": test, "statistic": float(stat), "p_value": float(p),
               "is_normal": normal_label if p >= alpha else abnormal_label}
    elif test == "ttest":
        stat, p = st.ttest_ind(sample, _num(df, col2), equal_var=False)
        out = {"test": test, "statistic": float(stat), "p_value": float(p),
               "significant": "yes" if p < alpha else "no"}
    elif test in {"pearson", "spearman"}:
        if col2 not in df.columns:
            raise KeyError(f"Column not found: {col2}")
        # Drop missing PAIRS, never independently drop and then zip unrelated rows.
        paired = df[[col, col2]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(paired) < 2 or not paired.map(math.isfinite).all().all():
            raise ValueError("Correlation requires at least two finite paired observations")
        function = st.pearsonr if test == "pearson" else st.spearmanr
        r, p = function(paired.iloc[:, 0], paired.iloc[:, 1])
        # Preserve the explicit method; infer no substitute from a normality test.
        relationship = "none" if p >= alpha else ("linear" if abs(r) >= relationship_threshold else "nonlinear")
        out = {"test": test, "statistic": float(r), "correlation_coefficient": float(r),
               "p_value": float(p), "relationship_type": relationship}
    else:
        raise ValueError(f"Unsupported test: {test}")
    if any(isinstance(v, float) and not math.isfinite(v) for v in out.values()):
        raise ValueError("Test produced non-finite evidence; check constant or insufficient samples")
    if round_to is not None:
        import warnings
        warnings.warn("round_to is deprecated and ignored; use terminal format_output_values", DeprecationWarning, stacklevel=2)
    return {"out_1": pd.DataFrame([out])}
