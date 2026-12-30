import os
import re
from typing import Any, Dict, List, Optional

import pandas as pd


def _coerce_numeric(series: pd.Series) -> pd.Series:
    """Robustly coerce a column to numeric, tolerating currency/units/ranges.
    Examples: '$1,234.5' -> 1234.5 ; '12%' -> 12 ; '$0-$10' -> 5 (range midpoint)."""
    direct = pd.to_numeric(series, errors="coerce")
    # Ablation: disable robust parsing -> plain to_numeric only
    if "no_value_parsing" in os.environ.get("FA_ABLATION", ""):
        return direct.dropna()
    if direct.notna().mean() >= 0.5:
        return direct.dropna()

    def parse(v):
        if v is None:
            return None
        nums = re.findall(r"-?\d+(?:\.\d+)?", str(v).replace(",", ""))
        if not nums:
            return None
        vals = [float(n) for n in nums]
        return sum(vals) / len(vals)  # midpoint for ranges, value otherwise

    return series.map(parse).astype(float).dropna()


_NUMERIC_SUPPORTED = {
    "mean": lambda s: s.mean(),
    "median": lambda s: s.median(),
    "std": lambda s: s.std(),
    "var": lambda s: s.var(),
    "min": lambda s: s.min(),
    "max": lambda s: s.max(),
    "sum": lambda s: s.sum(),
    "count": lambda s: s.count(),
    "range": lambda s: s.max() - s.min(),
    "skew": lambda s: s.skew(),
    "kurtosis": lambda s: s.kurtosis(),
    "q1": lambda s: s.quantile(0.25),
    "q3": lambda s: s.quantile(0.75),
    "iqr": lambda s: s.quantile(0.75) - s.quantile(0.25),
}

_CATEGORICAL_SUPPORTED = {"count", "unique", "unique_count", "nunique", "mode", "top", "top_freq", "min", "max"}


def _categorical_summary(series: pd.Series, stats: List[str]) -> Dict[str, Any]:
    values = series.dropna().astype(str)
    counts = values.value_counts()
    top = counts.index[0] if not counts.empty else None
    out: Dict[str, Any] = {}

    for stat in stats:
        if stat == "count":
            out[stat] = int(values.count())
        elif stat in {"unique", "unique_count", "nunique"}:
            out[stat] = int(values.nunique())
        elif stat in {"mode", "top"}:
            out[stat] = top
        elif stat == "top_freq":
            out[stat] = int(counts.iloc[0]) if not counts.empty else 0
        elif stat == "min":
            out[stat] = values.min() if not values.empty else None
        elif stat == "max":
            out[stat] = values.max() if not values.empty else None
        else:
            out[stat] = None
    return out


def execute(
    df: pd.DataFrame,
    col: Optional[str] = None,
    columns: Optional[List[str]] = None,
    stats: Optional[List[str]] = None,
    round_to: Optional[int] = None,
    ddof: int = 1,
) -> Dict[str, Any]:
    """Compute descriptive statistics for numeric columns, with a categorical
    fallback for count/unique/mode-style summaries.

    Non-numeric columns should not crash open-ended analysis workflows. For
    categorical columns we return safe descriptive signals and fill unsupported
    numeric statistics with None, so downstream text generation can still use the
    evidence without pretending a mean/std exists.
    """
    if df is None:
        raise ValueError("descriptive_stats requires an input DataFrame")
    if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
        raise ValueError("ddof must be a nonnegative integer")

    if round_to is not None:
        import warnings
        warnings.warn("round_to is deprecated and ignored; use terminal format_output_values", DeprecationWarning, stacklevel=2)

    target_cols = columns or ([col] if col else None)
    if not target_cols:
        target_cols = [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().any()]
    missing = [c for c in target_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")

    aliases = {"n_unique": "unique_count", "num_unique": "unique_count", "frequency": "top_freq",
               "q25": "q1", "q50": "median", "q75": "q3", "25%": "q1", "50%": "median", "75%": "q3"}
    wanted = [aliases.get(str(s).lower(), str(s).lower()) for s in (stats or ["mean", "median", "std", "min", "max"])]
    bad = [s for s in wanted if s not in _NUMERIC_SUPPORTED and s not in _CATEGORICAL_SUPPORTED]
    if bad:
        raise ValueError(
            f"Unsupported stats {bad}; supported: "
            f"{sorted(set(_NUMERIC_SUPPORTED) | _CATEGORICAL_SUPPORTED)}"
        )

    single = len(target_cols) == 1
    rows = []
    for c in target_cols:
        numeric_required = any(s in _NUMERIC_SUPPORTED and s not in _CATEGORICAL_SUPPORTED for s in wanted)
        direct_numeric = pd.to_numeric(df[c], errors="coerce")
        should_try_numeric = numeric_required or direct_numeric.notna().any()
        series = _coerce_numeric(df[c])
        # For a single input column, omit the name field so the terminal answer
        # operator reads the statistic value, not the column name.
        row = {} if single else {"column": c}
        if series.empty or not should_try_numeric:
            row.update(_categorical_summary(df[c], wanted))
            row["value_type"] = "categorical"
        else:
            if ("skew" in wanted and len(series) < 3) or ("kurtosis" in wanted and len(series) < 4):
                raise ValueError("Not enough finite observations for requested distribution moments")
            for s in wanted:
                if s in _NUMERIC_SUPPORTED:
                    val = series.std(ddof=ddof) if s == "std" else (
                        series.var(ddof=ddof) if s == "var" else _NUMERIC_SUPPORTED[s](series)
                    )
                    if pd.notna(val):
                        row[s] = float(val)
                    else:
                        row[s] = None
                else:
                    row.update(_categorical_summary(df[c], [s]))
            row["value_type"] = "numeric"
        rows.append(row)

    return {"out_1": pd.DataFrame(rows)}
