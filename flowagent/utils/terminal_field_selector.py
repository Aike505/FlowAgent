from typing import Any

import pandas as pd

from flowagent.utils.schema_grounding import infer_query_tags, normalize_column_name


ENTITY_HINTS = ["who", "which entity", "which name", "which identifier", "what title"]
NUMERIC_HINTS = ["how many", "how much", "total", "combined", "number", "sum", "difference", "more"]
DATE_HINTS = ["when", "date", "year", "season", "month", "airdate", "air date"]


def infer_answer_mode(query_text: str, task_type: str = "") -> str:
    lowered = normalize_column_name(query_text)
    if task_type == "verification":
        return "verification"
    if any(token in lowered for token in NUMERIC_HINTS):
        return "single_value"
    if any(token in lowered for token in DATE_HINTS):
        return "single_value"
    if any(token in lowered for token in ENTITY_HINTS):
        return "list" if any(token in lowered for token in ["which two", "which three", "which records", "which entities"]) else "single_value"
    return "single_value"


def select_terminal_column(
    df: pd.DataFrame,
    query_text: str,
    preferred_columns: list[str] | None = None,
) -> str | None:
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None

    candidates = [column for column in df.columns if not _is_empty_column(df[column])]
    if not candidates:
        return None

    preferred_columns = [column for column in (preferred_columns or []) if column in candidates]
    if len(preferred_columns) == 1:
        return preferred_columns[0]

    query_tags = set(infer_query_tags(query_text))
    answer_mode = infer_answer_mode(query_text)
    sample_row = df.iloc[0].to_dict()

    ranked: list[tuple[int, str]] = []
    for column in candidates:
        score = _score_column(column, query_text, query_tags, answer_mode, sample_row.get(column), preferred_columns)
        ranked.append((score, column))

    ranked.sort(key=lambda item: (item[0], item[1]))
    return ranked[0][1] if ranked else None


def format_terminal_prediction(
    df: pd.DataFrame,
    query_text: str,
    preferred_columns: list[str] | None = None,
) -> Any:
    column = select_terminal_column(df, query_text, preferred_columns=preferred_columns)
    if column is None:
        return None

    values = [_normalize_value(value) for value in df[column].tolist()]
    values = [value for value in values if value not in {"None", ""}]
    if not values:
        return "None"

    answer_mode = infer_answer_mode(query_text)
    if answer_mode == "list":
        deduped: list[str] = []
        for value in values:
            if value not in deduped:
                deduped.append(value)
        return deduped

    return values[0]


def _score_column(
    column: str,
    query_text: str,
    query_tags: set[str],
    answer_mode: str,
    sample_value: Any,
    preferred_columns: list[str],
) -> int:
    lowered_col = normalize_column_name(column)
    lowered_query = normalize_column_name(query_text)
    score = 100

    if column in preferred_columns:
        score -= 30

    if lowered_col in lowered_query:
        score -= 35

    if "count" in query_tags and any(token in lowered_col for token in ["count", "total", "sum", "difference", "points", "score"]):
        score -= 20
    if "date" in query_tags and any(token in lowered_col for token in ["date", "year", "season", "month"]):
        score -= 20
    if "entity" in query_tags and any(token in lowered_col for token in ["name", "title", "label", "identifier", "id", "key", "code"]):
        score -= 20

    is_numeric = _looks_numeric(sample_value)
    if answer_mode == "single_value" and any(token in lowered_query for token in NUMERIC_HINTS + DATE_HINTS):
        if is_numeric or any(token in lowered_col for token in ["date", "year", "season", "month"]):
            score -= 10
    if answer_mode in {"single_value", "list"} and any(token in lowered_query for token in ENTITY_HINTS):
        if is_numeric:
            score += 15

    if any(token in lowered_col for token in ["index", "id", "row", "order"]) and lowered_col not in lowered_query:
        score += 10

    return score


def _looks_numeric(value: Any) -> bool:
    text = str(value).strip().replace(",", "")
    if not text or text.lower() in {"none", "nan", "null"}:
        return False
    try:
        float(text)
        return True
    except Exception:
        return False


def _normalize_value(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "None"
    text = str(value).strip()
    if not text:
        return "None"
    if _looks_numeric(text):
        numeric = float(text.replace(",", ""))
        if numeric.is_integer():
            integer = int(numeric)
            if abs(integer) >= 1000:
                return f"{integer:,}"
            return str(integer)
    return text


def _is_empty_column(series: pd.Series) -> bool:
    for value in series.tolist():
        if _normalize_value(value) not in {"None", ""}:
            return False
    return True
