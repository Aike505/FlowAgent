from typing import Dict

import pandas as pd


def _sort_key(series: pd.Series) -> pd.Series:
    numeric = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("−", "-", regex=False)
        .str.replace("âˆ’", "-", regex=False)
        .str.strip()
    )
    numeric = pd.to_numeric(numeric, errors="coerce")
    if numeric.notna().any():
        return numeric

    extracted_year = pd.to_numeric(series.astype(str).str.extract(r"(1[0-9]{3}|20[0-9]{2})", expand=False), errors="coerce")
    if extracted_year.notna().any():
        return extracted_year

    datetime_series = pd.to_datetime(series, errors="coerce")
    if datetime_series.notna().any():
        return datetime_series

    return series.astype(str).str.lower()


def execute(df: pd.DataFrame, sort_col: str, k: int = 10, ascending: bool = False) -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("top_k requires an input DataFrame")
    if sort_col not in df.columns:
        raise ValueError(f"Column not found in DataFrame: {sort_col}")

    working = df.copy()
    working["__sort_key__"] = _sort_key(working[sort_col])
    sorted_df = working.sort_values(by="__sort_key__", ascending=ascending, na_position="last").reset_index(drop=True)
    k = max(1, int(k))
    if len(sorted_df) <= k:
        top_df = sorted_df
    else:
        boundary_value = sorted_df.iloc[k - 1]["__sort_key__"]
        if ascending:
            mask = sorted_df["__sort_key__"] <= boundary_value
        else:
            mask = sorted_df["__sort_key__"] >= boundary_value
        top_df = sorted_df[mask]

    top_df = top_df.drop(columns=["__sort_key__"]).reset_index(drop=True)
    return {"out_1": top_df}
