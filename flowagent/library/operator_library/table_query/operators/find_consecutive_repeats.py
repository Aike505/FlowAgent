from typing import Dict, Optional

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


def execute(
    df: pd.DataFrame,
    order_col: Optional[str],
    value_col: str,
    run_length: int = 3,
    columns: Optional[list] = None,
    ascending: bool = True,
) -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("find_consecutive_repeats requires an input DataFrame")
    if order_col is None:
        order_col = _infer_order_col(df)
    if order_col not in df.columns:
        raise KeyError(f"Column not found: {order_col}")
    if value_col not in df.columns:
        raise KeyError(f"Column not found: {value_col}")

    run_length = int(run_length)
    if run_length < 2:
        raise ValueError("run_length must be at least 2")

    working = df.copy()
    working["__sort_key__"] = _sort_key(working[order_col])
    working["__value_key__"] = working[value_col].astype(str).str.strip().str.lower()
    working = working.sort_values(by="__sort_key__", ascending=ascending, na_position="last").reset_index(drop=True)

    run_start = 0
    while run_start < len(working):
        current_value = working.iloc[run_start]["__value_key__"]
        run_end = run_start + 1
        while run_end < len(working) and working.iloc[run_end]["__value_key__"] == current_value:
            run_end += 1

        if current_value not in {"", "none", "nan"} and (run_end - run_start) >= run_length:
            result = working.iloc[run_start:run_start + run_length].drop(columns=["__sort_key__", "__value_key__"])
            if columns:
                missing = [column for column in columns if column not in result.columns]
                if missing:
                    raise KeyError(f"Columns not found: {missing}")
                result = result[columns]
            return {"out_1": result.reset_index(drop=True)}

        run_start = run_end

    raise ValueError("No consecutive repeated value sequence found")


def _infer_order_col(df: pd.DataFrame) -> str | None:
    hints = ["date", "year", "season", "round", "week", "episode", "rank", "position", "game"]
    for hint in hints:
        for column in df.columns:
            if hint in str(column).lower():
                return column
    return df.columns[0] if len(df.columns) > 0 else None
