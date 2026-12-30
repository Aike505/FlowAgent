from typing import Dict, List, Union

import pandas as pd


MONTH_MAP = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def _month_day_key(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.lower().str.replace(",", " ", regex=False)
    extracted = normalized.str.extract(
        r"(?P<month>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(?P<day>\d{1,2})"
    )
    if extracted["month"].notna().any():
        month_num = extracted["month"].map(MONTH_MAP)
        day_num = pd.to_numeric(extracted["day"], errors="coerce")
        return month_num * 100 + day_num
    return pd.Series([pd.NA] * len(series), index=series.index)


def _normalized_numeric_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace(",", "", regex=False).str.strip()


def _sort_key(series: pd.Series) -> pd.Series:
    datetime_series = pd.to_datetime(series, errors="coerce")
    if datetime_series.notna().any():
        return datetime_series

    month_day = _month_day_key(series)
    if month_day.notna().any():
        year_part = pd.to_numeric(series.astype(str).str.extract(r"(1[0-9]{3}|20[0-9]{2})", expand=False), errors="coerce")
        if year_part.notna().any():
            return year_part.fillna(0) * 10000 + month_day.fillna(0)
        return month_day

    numeric = pd.to_numeric(_normalized_numeric_text(series), errors="coerce")
    if numeric.notna().any():
        return numeric

    extracted_year = pd.to_numeric(series.astype(str).str.extract(r"(1[0-9]{3}|20[0-9]{2})", expand=False), errors="coerce")
    if extracted_year.notna().any():
        return extracted_year

    return series.astype(str).str.lower()


def execute(df: pd.DataFrame, sort_cols: Union[List[str], str], ascending: bool = True) -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("sort_by requires an input DataFrame")

    if isinstance(sort_cols, str):
        sort_cols = [sort_cols]
    if not sort_cols:
        raise ValueError("sort_by requires at least one sort column")

    missing = [column for column in sort_cols if column not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in DataFrame: {missing}")

    working = df.copy()
    helper_cols = []
    for idx, column in enumerate(sort_cols):
        helper = f"__sort_key_{idx}__"
        working[helper] = _sort_key(working[column])
        helper_cols.append(helper)

    sorted_df = working.sort_values(by=helper_cols, ascending=ascending, na_position="last").drop(
        columns=helper_cols
    )
    return {"out_1": sorted_df.reset_index(drop=True)}
