from __future__ import annotations

from typing import Dict, Sequence

import pandas as pd


def _key_list(keys: str | Sequence[str]) -> list[str]:
    if isinstance(keys, str):
        normalized = [keys]
    elif isinstance(keys, (list, tuple)):
        normalized = [str(item) for item in keys]
    else:
        raise TypeError("exclude_rows_by_keys.keys must be a string or list of strings")
    if not normalized or any(not item for item in normalized):
        raise ValueError("exclude_rows_by_keys.keys must not be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError("exclude_rows_by_keys.keys must be unique")
    return normalized


def execute(
    data: pd.DataFrame,
    exclusions: pd.DataFrame,
    keys: str | Sequence[str],
) -> Dict[str, pd.DataFrame]:
    """Remove rows from ``data`` whose key tuple occurs in ``exclusions``."""
    if not isinstance(data, pd.DataFrame) or not isinstance(exclusions, pd.DataFrame):
        raise TypeError("exclude_rows_by_keys requires DataFrame data and exclusions")
    key_columns = _key_list(keys)
    missing_data = [key for key in key_columns if key not in data.columns]
    missing_exclusions = [key for key in key_columns if key not in exclusions.columns]
    if missing_data or missing_exclusions:
        raise KeyError(
            "exclude_rows_by_keys missing key columns; "
            f"data={missing_data}, exclusions={missing_exclusions}"
        )
    if exclusions.empty:
        return {"out_1": data.copy()}
    if len(key_columns) == 1:
        excluded = exclusions[key_columns[0]].drop_duplicates()
        mask = data[key_columns[0]].isin(excluded)
    else:
        excluded = pd.MultiIndex.from_frame(
            exclusions[key_columns].drop_duplicates(), names=key_columns
        )
        mask = pd.MultiIndex.from_frame(data[key_columns], names=key_columns).isin(
            excluded
        )
    return {"out_1": data.loc[~mask].copy()}
