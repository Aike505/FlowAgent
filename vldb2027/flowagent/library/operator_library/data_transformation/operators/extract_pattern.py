import re
import unicodedata
from typing import Dict

import pandas as pd


MONTH_ALIASES = {
    "jan": "January",
    "january": "January",
    "feb": "February",
    "february": "February",
    "mar": "March",
    "march": "March",
    "apr": "April",
    "april": "April",
    "may": "May",
    "jun": "June",
    "june": "June",
    "jul": "July",
    "july": "July",
    "aug": "August",
    "august": "August",
    "sep": "September",
    "sept": "September",
    "september": "September",
    "oct": "October",
    "october": "October",
    "nov": "November",
    "november": "November",
    "dec": "December",
    "december": "December",
}


def _extract_match_value(match: re.Match, group_index: int):
    if not match.groups():
        return match.group(0)

    capture_index = 1 if int(group_index) <= 0 else int(group_index)
    if capture_index > len(match.groups()):
        raise IndexError(
            f"group_index {group_index} exceeds available capture groups ({len(match.groups())})"
        )
    return match.group(capture_index)


def _normalize_extracted_value(value):
    if value is None:
        return None

    text = str(value).strip()
    normalized = text.lower().rstrip(".")
    if normalized in MONTH_ALIASES:
        return MONTH_ALIASES[normalized]
    return text


def _normalize_source_text(value: str) -> str:
    text = str(value).replace("\xa0", " ")
    text = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("–", "-").replace("—", "-")
    return text


def _normalize_pattern(pattern: str) -> str:
    text = str(pattern)
    while "\\\\" in text:
        text = text.replace("\\\\", "\\")
    return text


def execute(
    df: pd.DataFrame,
    field: str,
    into: str,
    pattern: str,
    group_index: int = 0,
    drop_unmatched: bool = False,
) -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("extract_pattern requires an input DataFrame")
    if field not in df.columns:
        raise KeyError(f"Column not found: {field}")

    compiled = re.compile(_normalize_pattern(pattern))
    extracted_values = []
    for value in df[field].fillna("").astype(str):
        normalized_value = _normalize_source_text(value)
        match = compiled.search(normalized_value)
        if not match:
            extracted_values.append(None)
            continue
        extracted_values.append(_normalize_extracted_value(_extract_match_value(match, group_index)))

    result = df.copy()
    # pandas 3 infers string dtype and replaces explicit None with NaN.
    result[into] = pd.Series(extracted_values, index=result.index, dtype=object)
    if drop_unmatched:
        result = result[result[into].notna()].reset_index(drop=True)
    return {"out_1": result}
