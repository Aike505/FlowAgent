import calendar
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Dict

import pandas as pd


NULL_LIKE_VALUES = {"", "none", "null", "nan", "n/a", "na", "?"}


def _normalize_text(value) -> str:
    text = str(value).replace("\xa0", " ").strip().lower()
    text = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("\\n", " ").replace("\n", " ")
    text = text.replace("½", " 1/2 ").replace("¼", " 1/4 ").replace("¾", " 3/4 ")
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def _resolve_column(df: pd.DataFrame, raw_col: str) -> str | None:
    normalized = _normalize_text(raw_col).strip("`")
    for column in df.columns:
        if _normalize_text(column) == normalized:
            return column
    return None


def _find_temporal_source_column(df: pd.DataFrame, pseudo_name: str) -> str | None:
    pseudo_name = _normalize_text(pseudo_name)
    if pseudo_name not in {"year", "month"}:
        return None

    for column in df.columns:
        normalized = _normalize_text(column)
        if "date" in normalized or "year" in normalized:
            return column
    return None


def _is_null_like(series: pd.Series) -> pd.Series:
    string_series = series.astype(str).map(_normalize_text)
    return series.isna() | string_series.isin(NULL_LIKE_VALUES)


def _to_month_number(value: str) -> int | None:
    normalized = _normalize_text(value).rstrip(".")
    for month_index in range(1, 13):
        full_name = calendar.month_name[month_index].lower()
        short_name = calendar.month_abbr[month_index].lower()
        if normalized in {full_name, short_name}:
            return month_index
    return None


def _extract_month_number(value: str) -> int | None:
    direct = _to_month_number(value)
    if direct is not None:
        return direct
    match = re.search(r"\b([a-z]{3,9})\b", _normalize_text(value))
    if not match:
        return None
    return _to_month_number(match.group(1))


def _month_alias_match(series_norm: pd.Series, value_norm: str) -> pd.Series | None:
    value_month = _extract_month_number(value_norm)
    if value_month is None:
        return None
    month_mask = series_norm.map(_extract_month_number) == value_month
    return month_mask if month_mask.any() else None


def _fuzzy_contains_mask(series_norm: pd.Series, value_norm: str) -> pd.Series:
    query_tokens = [token for token in re.findall(r"[a-z0-9]+", value_norm) if token]
    if not query_tokens:
        return pd.Series([False] * len(series_norm), index=series_norm.index)

    def _row_matches(item: str) -> bool:
        row_tokens = [token for token in re.findall(r"[a-z0-9]+", item) if token]
        for query_token in query_tokens:
            for row_token in row_tokens:
                if SequenceMatcher(None, query_token, row_token).ratio() >= 0.8:
                    return True
        return False

    return series_norm.map(_row_matches)


def _normalize_numeric_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    numeric = pd.to_numeric(cleaned, errors="coerce")
    if numeric.notna().any():
        return numeric

    extracted_year = cleaned.str.extract(r"(1[0-9]{3}|20[0-9]{2})", expand=False)
    return pd.to_numeric(extracted_year, errors="coerce")


def _normalize_datetime_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    return pd.to_datetime(cleaned, errors="coerce")


def _is_precise_equality_literal(value_norm: str) -> bool:
    if any(ch.isdigit() for ch in value_norm):
        return True
    if len(value_norm.split()) >= 2:
        return True
    if any(token in value_norm for token in ["(", ")", "/", "-"]):
        return True
    return False


def _wrap_column_names(df: pd.DataFrame, condition: str) -> str:
    safe_condition = condition
    for col in sorted(df.columns, key=len, reverse=True):
        pattern = re.escape(str(col))
        safe_condition = re.sub(rf"(?<!`)\b{pattern}\b(?!`)", f"`{col}`", safe_condition)
    safe_condition = re.sub(r"(?i)\bis\s+null\b", "== None", safe_condition)
    safe_condition = re.sub(r"(?i)\bis\s+not\s+null\b", "!= None", safe_condition)
    return safe_condition


def _split_boolean_condition(condition: str):
    return [part for part in re.split(r"\s+(or|and)\s+", condition, flags=re.IGNORECASE) if part]


def _token_overlap_mask(series_norm: pd.Series, value_norm: str) -> pd.Series:
    tokens = [token for token in re.findall(r"[a-z0-9]+", value_norm) if len(token) >= 3]
    if not tokens:
        return pd.Series([False] * len(series_norm), index=series_norm.index)

    token_set = set(tokens)

    def _row_matches(item: str) -> bool:
        row_tokens = {token for token in re.findall(r"[a-z0-9]+", item) if len(token) >= 3}
        if not row_tokens:
            return False
        overlap = len(token_set & row_tokens)
        if overlap <= 0:
            return False
        if len(row_tokens) <= 3 and overlap == len(row_tokens):
            return True
        required = max(2, min(3, len(token_set)))
        coverage = overlap / max(1, min(len(token_set), len(row_tokens)))
        return overlap >= required and coverage >= 0.6

    return series_norm.map(_row_matches)


def _apply_simple_condition(df: pd.DataFrame, condition: str) -> pd.DataFrame:
    normalized_condition = condition.replace("\\n", " ").replace("\n", " ")
    normalized_condition = re.sub(r"(?i)\bequals\b", "=", normalized_condition)

    null_match = re.fullmatch(r"\s*([a-zA-Z0-9_ /:\-]+)\s+is\s+null\s*\Z", normalized_condition, flags=re.IGNORECASE)
    not_null_match = re.fullmatch(r"\s*([a-zA-Z0-9_ /:\-]+)\s+is\s+not\s+null\s*\Z", normalized_condition, flags=re.IGNORECASE)

    if null_match or not_null_match:
        raw_col = (null_match or not_null_match).group(1).strip().strip("`")
        real_col = _resolve_column(df, raw_col)
        if real_col is None:
            return pd.DataFrame(columns=df.columns)
        null_like = _is_null_like(df[real_col])
        return df[null_like] if null_match else df[~null_like]

    match = re.match(r"[`']?([a-zA-Z0-9_ /:\-]+)[`']?\s*(==|=|!=|>=|<=|>|<|contains)\s*(.*)", normalized_condition)
    if not match:
        return pd.DataFrame(columns=df.columns)

    col_raw, op, val_raw = match.groups()
    real_col = _resolve_column(df, col_raw.strip().strip("`"))
    pseudo_col = None
    if real_col is None:
        pseudo_col = _normalize_text(col_raw).strip("`")
        real_col = _find_temporal_source_column(df, pseudo_col)
    if real_col is None:
        return pd.DataFrame(columns=df.columns)

    value = val_raw.strip().strip("'").strip('"')
    series = df[real_col]
    series_norm = series.astype(str).map(_normalize_text)
    value_norm = _normalize_text(value)

    if value in {"\\0", "\0"}:
        value_norm = ""

    if op in {"==", "="}:
        if value_norm == "":
            return df[_is_null_like(series)]

        if pseudo_col == "year":
            numeric_series = pd.to_numeric(series.astype(str).str.extract(r"(1[0-9]{3}|20[0-9]{2})", expand=False), errors="coerce")
            numeric_value = float(str(value).replace(",", "").strip())
            return df[numeric_series == numeric_value]
        if pseudo_col == "month":
            numeric_series = series.astype(str).map(_extract_month_number)
            numeric_value = float(str(value).replace(",", "").strip())
            return df[numeric_series == numeric_value]

        exact_mask = series_norm == value_norm
        if exact_mask.any():
            return df[exact_mask]

        month_mask = _month_alias_match(series_norm, value_norm)
        if month_mask is not None:
            return df[month_mask]

        if _is_precise_equality_literal(value_norm):
            return df.iloc[0:0]

        contains_mask = series_norm.str.contains(re.escape(value_norm), regex=True, na=False)
        if not contains_mask.any():
            contains_mask = _token_overlap_mask(series_norm, value_norm)
        if not contains_mask.any():
            contains_mask = _fuzzy_contains_mask(series_norm, value_norm)
        return df[contains_mask]

    if op == "!=":
        if value_norm == "":
            return df[~_is_null_like(series)]
        return df[series_norm != value_norm]

    if op == "contains":
        contains_mask = series_norm.str.contains(re.escape(value_norm), regex=True, na=False)
        if not contains_mask.any():
            month_mask = _month_alias_match(series_norm, value_norm)
            if month_mask is not None:
                return df[month_mask]
            contains_mask = _token_overlap_mask(series_norm, value_norm)
        if not contains_mask.any():
            contains_mask = _fuzzy_contains_mask(series_norm, value_norm)
        return df[contains_mask]

    if pseudo_col == "year":
        numeric_series = pd.to_numeric(series.astype(str).str.extract(r"(1[0-9]{3}|20[0-9]{2})", expand=False), errors="coerce")
    elif pseudo_col == "month":
        numeric_series = series.astype(str).map(_extract_month_number)
    else:
        numeric_series = _normalize_numeric_series(series)
    numeric_text = str(value).replace(",", "").strip()
    try:
        numeric_value = float(numeric_text)
    except ValueError:
        datetime_series = _normalize_datetime_series(series)
        datetime_value = pd.to_datetime(numeric_text, errors="coerce")
        if pd.notna(datetime_value) and datetime_series.notna().any():
            if op == ">":
                return df[datetime_series > datetime_value]
            if op == "<":
                return df[datetime_series < datetime_value]
            if op == ">=":
                return df[datetime_series >= datetime_value]
            if op == "<=":
                return df[datetime_series <= datetime_value]
        return pd.DataFrame(columns=df.columns)

    if op == ">":
        return df[numeric_series > numeric_value]
    if op == "<":
        return df[numeric_series < numeric_value]
    if op == ">=":
        return df[numeric_series >= numeric_value]
    if op == "<=":
        return df[numeric_series <= numeric_value]
    return pd.DataFrame(columns=df.columns)


def _evaluate_boolean_condition(df: pd.DataFrame, condition: str) -> pd.DataFrame:
    parts = _split_boolean_condition(condition)
    if len(parts) == 1:
        return _apply_simple_condition(df, condition)

    current = None
    pending_op = None
    for part in parts:
        lowered = part.lower()
        if lowered in {"or", "and"}:
            pending_op = lowered
            continue

        part_df = _apply_simple_condition(df, part)
        if current is None:
            current = part_df
            continue

        if pending_op == "or":
            current = pd.concat([current, part_df]).drop_duplicates().reset_index(drop=True)
        elif pending_op == "and":
            keep_index = current.index.intersection(part_df.index)
            current = df.loc[keep_index].reset_index(drop=True)
        else:
            current = part_df

    return current if current is not None else pd.DataFrame(columns=df.columns)


def _filter_with_condition(df: pd.DataFrame, condition: str) -> pd.DataFrame:
    if df.empty or not condition:
        return df

    condition = condition.replace("\\n", " ").replace("\n", " ")
    condition = re.sub(r"(?i)\bequals\b", "=", condition)

    safe_condition = _wrap_column_names(df, condition)
    should_skip_query = bool(
        re.search(r"(>=|<=|>|<)\s*['\"][^'\"]*[a-zA-Z][^'\"]*['\"]", condition)
    )
    if not should_skip_query:
        try:
            result = df.query(safe_condition, engine="python")
            if not result.empty:
                return result
        except Exception:
            pass

    return _evaluate_boolean_condition(df, condition)


def execute(df: pd.DataFrame, condition: str) -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("filter_rows requires an input DataFrame")
    return {"out_1": _filter_with_condition(df, condition)}
