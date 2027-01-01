from __future__ import annotations

from typing import Dict, Optional

import pandas as pd
from scipy import stats


def execute(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    alpha: float = 0.05,
    output_columns: Optional[Dict[str, str]] = None,
    test_type_label: str = "Kruskal-Wallis",
    reject_label: str = "reject_null",
    retain_label: str = "fail_to_reject_null",
    reject_comment: str = "group_distributions_differ",
    retain_comment: str = "insufficient_evidence_of_difference",
) -> Dict[str, pd.DataFrame]:
    """Run a Kruskal-Wallis test over two or more observed groups."""
    if df is None:
        raise ValueError("kruskal_wallis_test requires an input DataFrame")
    missing = [name for name in (value_col, group_col) if name not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    working = df[[group_col, value_col]].copy()
    working[value_col] = pd.to_numeric(working[value_col], errors="coerce")
    samples = [
        group[value_col].dropna().to_numpy()
        for _, group in working.groupby(group_col, dropna=True)
    ]
    samples = [sample for sample in samples if len(sample)]
    if len(samples) < 2:
        raise ValueError("Kruskal-Wallis requires at least two non-empty groups")
    statistic, p_value = stats.kruskal(*samples, nan_policy="omit")
    reject = bool(float(p_value) < float(alpha))
    values = {
        "test_type": str(test_type_label),
        "statistic": float(statistic),
        "p_value": float(p_value),
        "decision": str(reject_label if reject else retain_label),
        "comment": str(reject_comment if reject else retain_comment),
    }
    mapping = dict(output_columns or {})
    unknown = sorted(set(mapping) - set(values))
    if unknown:
        raise ValueError(f"Unknown Kruskal output roles: {unknown}")
    row = {mapping.get(role, role): value for role, value in values.items()}
    return {"out_1": pd.DataFrame([row])}
