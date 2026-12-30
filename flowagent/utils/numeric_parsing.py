import re
from typing import Any

import pandas as pd


NULL_LIKE_TEXTS = {"", "-", "--", "n/a", "na", "none", "null", "nan", "?"}
UNICODE_FRACTION_MAP = {
    "\u00bd": " 1/2 ",
    "\u00bc": " 1/4 ",
    "\u00be": " 3/4 ",
}
NUMBER_PATTERN = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def normalize_numeric_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, (int, float)) and not pd.isna(value):
        return str(value)

    text = str(value).strip()
    for source, target in UNICODE_FRACTION_MAP.items():
        text = text.replace(source, target)
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_numeric_tokens(value: Any) -> list[str]:
    text = normalize_numeric_text(value)
    if not text:
        return []
    return NUMBER_PATTERN.findall(text)


def parse_numeric_value(value: Any, *, prefer: str = "first") -> float | None:
    if value is None:
        return None

    if isinstance(value, (int, float)) and not pd.isna(value):
        return float(value)

    text = normalize_numeric_text(value)
    if not text or text.lower() in NULL_LIKE_TEXTS:
        return None

    try:
        return float(text.replace(",", ""))
    except Exception:
        pass

    tokens = extract_numeric_tokens(text)
    if not tokens:
        return None

    values: list[float] = []
    for token in tokens:
        try:
            values.append(float(token.replace(",", "")))
        except Exception:
            continue
    if not values:
        return None

    if prefer == "largest_magnitude":
        return max(values, key=abs)
    if prefer == "last":
        return values[-1]
    return values[0]


def to_numeric_series(series: pd.Series, *, prefer: str = "first") -> pd.Series:
    return series.map(lambda value: parse_numeric_value(value, prefer=prefer))


def is_numeric_like_series(series: pd.Series, *, threshold: float = 0.5) -> bool:
    numeric = to_numeric_series(series)
    if len(series) == 0:
        return False
    return float(numeric.notna().mean()) >= threshold
