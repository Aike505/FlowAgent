import re
import ast
from typing import Any, Iterable

import pandas as pd
from flowagent.utils.terminal_field_selector import format_terminal_prediction, select_terminal_column


ENTITY_PRIORITY = [
    "name",
    "title",
    "label",
    "identifier",
    "id",
    "key",
    "code",
]


def infer_wtq_prediction(task: dict, dsl_code: str, exec_res: Any) -> Any:
    primary = exec_res.get("out_1") if isinstance(exec_res, dict) else exec_res
    query = str(task.get("query_raw", "")).strip()
    lowered = query.lower()

    if isinstance(primary, pd.DataFrame):
        if primary.empty:
            return "None"
        return _extract_from_dataframe(primary, lowered, dsl_code)

    if primary is None:
        return "None"
    if isinstance(primary, (int, float, bool)):
        return _format_scalar_answer(primary, lowered)

    text = str(primary).strip()
    if text.lower() == "none":
        return "None"
    structured = _extract_from_structured_text(text, lowered)
    if structured is not None:
        return structured
    return _format_scalar_answer(text, lowered)


def _extract_from_dataframe(df: pd.DataFrame, lowered_query: str, dsl_code: str) -> Any:
    if df.shape == (1, 1):
        value = df.iloc[0, 0]
        return _format_scalar_answer(value, lowered_query)

    answer_op_info = _extract_answer_op_info(dsl_code)
    if answer_op_info is not None:
        direct = _extract_by_answer_op(df, answer_op_info)
        if direct is not None:
            return direct

    # A one-row entity question has already isolated the relevant record.
    # Prefer an entity-like public schema field before generic numeric scoring;
    # this is domain-neutral and does not depend on benchmark vocabulary.
    if _is_entity_question(lowered_query) and len(df) == 1:
        derived = _extract_entity_answer(df)
        if derived is not None:
            return [derived]

    semantic_direct = format_terminal_prediction(df, lowered_query)
    if semantic_direct not in {None, "None"}:
        if isinstance(semantic_direct, list):
            return semantic_direct
        if len(df) == 1:
            return [semantic_direct] if (_is_entity_question(lowered_query) or _is_date_question(lowered_query)) else semantic_direct

    if _is_numeric_question(lowered_query):
        derived = _extract_numeric_answer(df, lowered_query)
        if derived is not None:
            return derived

    if _is_date_question(lowered_query) and len(df) == 1:
        derived = _extract_single_column_value(df, lambda column: "date" in column.lower() or "year" in column.lower())
        if derived is not None:
            return [derived]

    if (_is_entity_question(lowered_query) or _is_date_question(lowered_query)) and len(df) > 1:
        list_answer = _extract_semantic_list(df, lowered_query)
        if list_answer is not None:
            return list_answer

    if len(df.columns) == 1 and len(df) <= 5:
        values = [_normalize_scalar(value) for value in df.iloc[:, 0].tolist() if _normalize_scalar(value) not in {"None", ""}]
        return values
    return None


def _normalize_scalar(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "None"
    text = str(value).strip()
    return text


def _format_scalar_answer(value: Any, lowered_query: str) -> str:
    text = _normalize_scalar(value)
    if re.fullmatch(r"\d{4}", text):
        return text

    numeric = _to_float(text)
    if numeric is not None and float(numeric).is_integer():
        integer = int(numeric)
        if abs(integer) >= 1000:
            return f"{integer:,}"
        return str(integer)
    return text


def _extract_from_structured_text(text: str, lowered_query: str) -> Any:
    evidence_match = re.search(r"Evidence:\s*(\[[\s\S]*\])\s*$", text)
    if not evidence_match:
        return None
    try:
        evidence = ast.literal_eval(evidence_match.group(1))
    except Exception:
        return None
    if not isinstance(evidence, list) or not evidence:
        return None

    df = pd.DataFrame(evidence)
    if df.empty:
        return None

    extracted = _extract_from_dataframe(df, lowered_query, "")
    if extracted is not None:
        return extracted
    return None


def _is_numeric_question(lowered_query: str) -> bool:
    return any(token in lowered_query for token in ["how many", "number of", "total", "combined", "score", "more"])


def _is_entity_question(lowered_query: str) -> bool:
    return any(token in lowered_query for token in ["which", "who", "what is the only", "in which"])


def _is_date_question(lowered_query: str) -> bool:
    return any(token in lowered_query for token in ["airdate", "date", "year", "when"])


def _extract_numeric_answer(df: pd.DataFrame, lowered_query: str) -> str | None:
    year_filters = _infer_year_filters(lowered_query)
    if year_filters:
        row = _best_data_row(df)
        if row is not None:
            total = 0.0
            used = 0
            for col in df.columns:
                if not re.fullmatch(r"(1[0-9]{3}|20[0-9]{2})", str(col)):
                    continue
                year = int(str(col))
                if not _year_matches(year, year_filters):
                    continue
                numeric = _to_float(row.get(col))
                if numeric is None:
                    continue
                total += numeric
                used += 1
            if used:
                return _normalize_number_like(total)

    semantic_cols = [col for col in df.columns if col.lower() in {"count", "total", "difference", "diff"}]
    for col in semantic_cols:
        value = _last_non_null(df[col])
        if value is not None:
            return _normalize_number_like(value)

    numeric_rows = []
    for _, row in df.iterrows():
        numeric_values = [_to_float(value) for value in row.tolist()]
        numeric_values = [value for value in numeric_values if value is not None]
        if numeric_values:
            numeric_rows.append(numeric_values)

    if len(numeric_rows) == 1 and len(numeric_rows[0]) == 1:
        return _normalize_number_like(numeric_rows[0][0])
    return None


def _extract_entity_answer(df: pd.DataFrame) -> str | None:
    preferred = select_terminal_column(df, "which entity", preferred_columns=None)
    if preferred is not None:
        value = _last_non_null(df[preferred])
        if value is not None and _to_float(value) is None:
            return _normalize_scalar(value)

    row = _best_data_row(df)
    if row is None:
        return None

    candidates = []
    for col in df.columns:
        value = _normalize_scalar(row.get(col))
        if value in {"None", ""}:
            continue
        if _to_float(value) is not None:
            continue
        candidates.append((_entity_priority(col), col, value))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def _extract_single_column_value(df: pd.DataFrame, predicate) -> str | None:
    for col in df.columns:
        if not predicate(col):
            continue
        value = _last_non_null(df[col])
        if value is not None:
            return _normalize_scalar(value)
    return None


def _extract_semantic_list(df: pd.DataFrame, lowered_query: str) -> list[str] | None:
    priority_terms = []
    if any(token in lowered_query for token in ["year", "season", "date", "when"]):
        priority_terms.extend(["year", "season", "date"])
    priority_terms.extend(ENTITY_PRIORITY)

    best_col = None
    best_rank = None
    for col in df.columns:
        lowered_col = str(col).lower()
        if all(_to_float(value) is not None for value in df[col].tolist() if _normalize_scalar(value) not in {"None", ""}):
            if not any(token in lowered_col for token in ["year", "season", "date"]):
                continue
        rank = len(priority_terms)
        for idx, token in enumerate(priority_terms):
            if token in lowered_col:
                rank = idx
                break
        if best_rank is None or rank < best_rank:
            best_col = col
            best_rank = rank

    if best_col is None:
        return None

    values = [_normalize_scalar(value) for value in df[best_col].tolist() if _normalize_scalar(value) not in {"None", ""}]
    return values or None


def _entity_priority(column: str) -> int:
    lowered = str(column).lower()
    for idx, token in enumerate(ENTITY_PRIORITY):
        if token in lowered:
            return idx
    return len(ENTITY_PRIORITY)


def _last_non_null(series: Iterable[Any]) -> Any | None:
    last = None
    for value in series:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        text = str(value).strip()
        if text == "" or text.lower() == "nan":
            continue
        last = value
    return last


def _best_data_row(df: pd.DataFrame) -> dict | None:
    best = None
    best_score = -1
    for _, row in df.iterrows():
        values = row.to_dict()
        score = 0
        for value in values.values():
            text = _normalize_scalar(value)
            if text in {"None", ""}:
                continue
            score += 1
            if _to_float(text) is None:
                score += 1
        if score > best_score:
            best = values
            best_score = score
    return best


def _infer_year_filters(lowered_query: str) -> list[tuple[str, int]]:
    filters: list[tuple[str, int]] = []
    for keyword, op in [("before", "<"), ("after", ">"), ("since", ">="), ("from", ">=")]:
        for match in re.finditer(rf"{keyword}\s+(1[0-9]{{3}}|20[0-9]{{2}})", lowered_query):
            filters.append((op, int(match.group(1))))
    return filters


def _year_matches(year: int, filters: list[tuple[str, int]]) -> bool:
    for op, boundary in filters:
        if op == "<" and not (year < boundary):
            return False
        if op == ">" and not (year > boundary):
            return False
        if op == ">=" and not (year >= boundary):
            return False
    return True


def _to_float(value: Any) -> float | None:
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null", "?", "-", "n/a", "na"}:
        return None
    text = text.replace(",", "")
    try:
        return float(text)
    except Exception:
        return None


def _normalize_number_like(value: Any) -> str:
    numeric = _to_float(value)
    if numeric is None:
        return _normalize_scalar(value)
    if float(numeric).is_integer():
        return str(int(numeric))
    return str(float(numeric))


def _extract_answer_op_info(dsl_code: str) -> dict | None:
    if not dsl_code:
        return None
    lines = [line.strip() for line in dsl_code.splitlines() if line.strip()]
    answer_lines = [line for line in lines if " op answer_" in line or " op generate_text_answer" in line]
    if not answer_lines:
        return None
    line = answer_lines[-1]
    if "answer_value" in line:
        col = _extract_named_string_arg(line, "col")
        return {"op": "answer_value", "col": col}
    if "answer_list" in line:
        col = _extract_named_string_arg(line, "col")
        return {"op": "answer_list", "col": col}
    if "generate_text_answer" in line:
        columns = _extract_named_list_arg(line, "columns")
        return {"op": "generate_text_answer", "columns": columns}
    return None


def _extract_by_answer_op(df: pd.DataFrame, answer_op_info: dict) -> Any | None:
    op = answer_op_info.get("op")
    if op == "answer_value":
        col = answer_op_info.get("col")
        if col and col in df.columns:
            value = _last_non_null(df[col])
            return _normalize_scalar(value) if value is not None else None
        if len(df.columns) == 1:
            return _normalize_scalar(df.iloc[0, 0])
    if op == "answer_list":
        col = answer_op_info.get("col")
        if col and col in df.columns:
            values = [_normalize_scalar(v) for v in df[col].tolist() if _normalize_scalar(v) not in {"None", ""}]
            return values if values else None
    if op == "generate_text_answer":
        columns = [col for col in answer_op_info.get("columns", []) if col in df.columns]
        if len(columns) == 1:
            values = [_normalize_scalar(v) for v in df[columns[0]].tolist() if _normalize_scalar(v) not in {"None", ""}]
            if len(values) == 1:
                return values[0]
            if values:
                return values
    return None


def _extract_named_string_arg(line: str, arg_name: str) -> str | None:
    match = re.search(rf'{arg_name}="([^"]+)"', line)
    return match.group(1) if match else None


def _extract_named_list_arg(line: str, arg_name: str) -> list[str]:
    match = re.search(rf'{arg_name}=\[([^\]]*)\]', line)
    if not match:
        return []
    raw = match.group(1)
    return [item.strip().strip('"').strip("'") for item in raw.split(",") if item.strip()]
