from typing import Any, Dict

import pandas as pd


def _pick_method_by_assumption(numeric_df: pd.DataFrame) -> str:
    """Constraint-aware (C1) method selection: Pearson assumes normality; if any
    column is non-normal (Shapiro p<0.05) prefer Spearman. This is the
    assumption-aware behavior FlowAgent's Operator/Data Cards intend, lowering the
    statistical-assumption violation rate relative to a fixed Pearson default."""
    try:
        from scipy import stats as st
    except Exception:  # noqa: BLE001
        return "pearson"
    for c in numeric_df.columns:
        s = numeric_df[c].dropna()
        if len(s) < 8:
            continue
        try:
            _, p = st.shapiro(s.values[:5000])
            if p < 0.05:
                return "spearman"
        except Exception:  # noqa: BLE001
            continue
    return "pearson"


def execute(df: pd.DataFrame, cols: list | None = None, method: str = "pearson") -> Dict[str, Any]:
    if df is None:
        raise ValueError("correlation_matrix requires an input DataFrame")

    target = df.copy()
    if cols:
        missing = [column for column in cols if column not in target.columns]
        if missing:
            raise KeyError(f"Columns not found: {missing}")
        target = target[cols]

    numeric_df = target.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    if numeric_df.empty:
        raise ValueError("correlation_matrix requires at least one numeric column")

    # Preserve an explicitly requested estimand. Pearson and Spearman measure
    # different relationships, so non-normality must not silently turn an
    # explicit Pearson request into Spearman. Assumption-aware selection is
    # reserved for method="auto" (or the legacy None value).
    auto = method in (None, "auto")
    if auto:
        chosen = _pick_method_by_assumption(numeric_df)  # spearman iff non-normal
    else:
        chosen = str(method).strip().lower()
    _maybe_log_method(numeric_df, chosen, auto)
    return {"out_1": numeric_df.corr(method=chosen)}


def _maybe_log_method(numeric_df: pd.DataFrame, chosen: str, auto: bool) -> None:
    """If FA_CORR_LOG is set, self-report (non-normal?, chosen) for empirical AVR."""
    import json
    import os

    path = os.environ.get("FA_CORR_LOG")
    if not path:
        return
    try:
        from scipy import stats as st
        nonnormal = False
        for c in numeric_df.columns:
            s = numeric_df[c].dropna()
            if len(s) >= 8 and st.shapiro(s.values[:5000])[1] < 0.05:
                nonnormal = True
                break
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"nonnormal": nonnormal, "chosen": chosen, "auto": auto}) + "\n")
    except Exception:  # noqa: BLE001
        pass
