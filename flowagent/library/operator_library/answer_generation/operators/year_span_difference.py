import re
from typing import Any, Dict

import pandas as pd


def _extract_year(value: Any) -> int | None:
    match = re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b", str(value))
    if not match:
        return None
    return int(match.group(1))


def execute(
    df: pd.DataFrame,
    col: str,
    base_year: int | None = None,
    row_index: int = 0,
    unit: str = "years",
) -> Dict[str, Any]:
    if df is None:
        raise ValueError("year_span_difference requires an input DataFrame")
    if col not in df.columns:
        raise KeyError(f"Column not found: {col}")
    if df.empty:
        raise ValueError("year_span_difference cannot operate on an empty DataFrame")

    values = df[col].tolist()
    years = [_extract_year(value) for value in values]
    years = [year for year in years if year is not None]
    if not years:
        raise ValueError("No parseable years found")

    if base_year is not None:
        row_index = int(row_index)
        current_year = _extract_year(df.iloc[row_index][col])
        if current_year is None:
            raise ValueError("Selected row does not contain a parseable year")
        diff = current_year - int(base_year)
    elif len(years) >= 2:
        diff = max(years) - min(years)
    else:
        raise ValueError("Need at least two parseable years when base_year is not provided")

    return {"out_1": f"{diff} {unit}"}
