from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


def execute(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_key: str,
    right_key: str,
    case_sensitive: bool = True,
    prefer_longest: bool = False,
    right_order_col: Optional[str] = None,
    right_output_renames: Optional[Dict[str, str]] = None,
) -> Dict[str, pd.DataFrame]:
    """Left join where a left key starts with a right key.

    Duplicate right keys are reduced to the latest right_order_col value when
    supplied; ambiguous prefix matches prefer the longest key.
    """
    if left is None or right is None:
        raise ValueError("prefix_match_join requires left and right DataFrames")
    if left_key not in left.columns or right_key not in right.columns:
        raise KeyError("left_key or right_key is missing")
    right_work = right.copy()
    if right_order_col:
        if right_order_col not in right_work.columns:
            raise KeyError(f"Column not found: {right_order_col}")
        right_work = right_work.sort_values(right_order_col).drop_duplicates(
            right_key, keep="last"
        )
    if right_output_renames:
        right_work = right_work.rename(columns=dict(right_output_renames))
        right_key = str(right_output_renames.get(right_key, right_key))
    right_keys = right_work[right_key].fillna("").astype(str)
    if not case_sensitive:
        right_keys = right_keys.str.lower()
    rows = []
    right_records = list(right_work.reset_index(drop=True).to_dict("records"))
    for _, left_row in left.iterrows():
        value = str(left_row.get(left_key, "") or "")
        compare = value if case_sensitive else value.lower()
        matches = [
            index
            for index, key in enumerate(right_keys.tolist())
            if key and compare.startswith(key)
        ]
        if matches and prefer_longest:
            matches = [max(matches, key=lambda index: len(str(right_keys.iloc[index])))]
        merged = left_row.to_dict()
        if matches:
            for name, item in right_records[matches[0]].items():
                target = name if name not in merged else f"{name}_right"
                merged[target] = item
        else:
            for name in right_work.columns:
                target = name if name not in merged else f"{name}_right"
                merged.setdefault(target, pd.NA)
        rows.append(merged)
    return {"out_1": pd.DataFrame(rows)}
