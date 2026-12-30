from typing import Any, Dict

import pandas as pd
import re


def _normalize_value(value: Any) -> str:
    if value is None:
        return "None"
    try:
        if pd.isna(value):
            return "None"
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text


def _try_year_difference(values: list[str], question: str | None) -> str | None:
    if not question:
        return None
    lowered = question.lower()
    if not any(token in lowered for token in ["how long", "difference", "after", "before"]):
        return None

    years = []
    for value in values:
        match = re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b", value)
        if match:
            years.append(int(match.group(1)))

    if len(years) < 2:
        return None

    years = sorted(years)
    diff = years[-1] - years[0]
    return f"{diff} years"


def _looks_numeric(text: str) -> bool:
    cleaned = text.replace(",", "").replace("−", "-").replace("âˆ’", "-").strip()
    return bool(re.fullmatch(r"-?\d+(\.\d+)?", cleaned))


def _sum_numeric_like_values(subset: pd.DataFrame) -> str | None:
    numeric_values = []
    for column in subset.columns:
        for raw_value in subset[column].tolist():
            value = _normalize_value(raw_value)
            if _looks_numeric(value):
                numeric_values.append(float(value.replace(",", "")))

    if len(numeric_values) < 2:
        return None

    total = sum(numeric_values)
    if float(total).is_integer():
        return str(int(total))
    return str(float(total))


def _entity_priority(column_name: str) -> int:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(column_name).strip().lower()).strip("_")
    if normalized in {"name", "title", "label"}:
        return 0
    if normalized.endswith(("_name", "_title", "_label")):
        return 1
    if normalized.endswith(("_id", "_key", "_code")):
        return 3
    return 2


def _choose_entity_value(subset: pd.DataFrame) -> str | None:
    candidates = []
    for column in subset.columns:
        value = _normalize_value(subset.iloc[0][column])
        if value in {"None", ""}:
            continue
        if _looks_numeric(value):
            continue
        candidates.append((_entity_priority(column), column, value))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def _question_priority(question: str | None, column_name: str) -> int:
    lowered_question = (question or "").lower()
    lowered_column = str(column_name).strip().lower()

    if any(token in lowered_question for token in ["year", "season", "date", "when", "which three consecutive years"]):
        if any(token in lowered_column for token in ["year", "season", "date"]):
            return -2

    if any(token in lowered_question for token in ["who", "which", "what is the only"]):
        if not _looks_numeric(lowered_column):
            return -1

    return 0


def _choose_primary_answer_column(subset: pd.DataFrame, question: str | None = None) -> str | None:
    ranked = []
    for column in subset.columns:
        sample_values = [_normalize_value(value) for value in subset[column].tolist()]
        non_empty = [value for value in sample_values if value not in {"None", ""}]
        if not non_empty:
            continue
        non_numeric = [value for value in non_empty if not _looks_numeric(value)]
        priority = _question_priority(question, column)
        if not non_numeric and priority >= 0:
            continue
        ranked.append((priority, _entity_priority(column), column))

    if not ranked:
        return None
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return ranked[0][2]


def _format_numeric_evidence(subset: pd.DataFrame) -> str | None:
    pairs = []
    for column in subset.columns:
        values = []
        for raw_value in subset[column].tolist():
            value = _normalize_value(raw_value)
            if value in {"None", ""}:
                continue
            if not _looks_numeric(value):
                return None
            if value not in values:
                values.append(value)
        if values:
            pairs.append(f"{column}=" + ", ".join(values))
    return ", ".join(pairs) if pairs else None


def _format_grouped_evidence(subset: pd.DataFrame, question: str | None) -> str | None:
    lowered = (question or "").lower()
    if not any(token in lowered for token in ["for each", "each group", "grouped", " by group"]):
        return None

    has_numeric = False
    has_label = False
    for column in subset.columns:
        values = [_normalize_value(value) for value in subset[column].tolist()]
        non_empty = [value for value in values if value not in {"None", ""}]
        if non_empty and all(_looks_numeric(value) for value in non_empty):
            has_numeric = True
        elif non_empty:
            has_label = True
    if not (has_numeric and has_label):
        return None

    rows = []
    for _, row in subset.iterrows():
        pairs = []
        for column in subset.columns:
            value = _normalize_value(row[column])
            if value not in {"None", ""}:
                pairs.append(f"{column}={value}")
        if pairs:
            rows.append(", ".join(pairs))
    return "; ".join(rows) if rows else None


def execute(
    df: pd.DataFrame,
    question: str | None = None,
    columns: list | None = None,
    max_rows: int = 3,
) -> Dict[str, Any]:
    if df is None:
        raise ValueError("generate_text_answer requires an input DataFrame")

    subset = df.copy()
    if columns:
        missing = [column for column in columns if column not in subset.columns]
        if missing:
            raise KeyError(f"Columns not found: {missing}")
        subset = subset[columns]

    subset = subset.head(int(max_rows))

    if subset.empty:
        return {"out_1": "None"}

    if subset.shape == (1, 1):
        return {"out_1": _normalize_value(subset.iloc[0, 0])}

    if len(subset) == 1 and len(subset.columns) > 1:
        lowered = (question or "").lower()
        if any(token in lowered for token in ["combined", "total", "sum"]) and not any(
            token in lowered for token in ["who", "which entity", "which name", "which identifier"]
        ):
            summed = _sum_numeric_like_values(subset)
            if summed is not None:
                return {"out_1": summed}
        entity_value = _choose_entity_value(subset)
        if entity_value is not None:
            return {"out_1": entity_value}

    if len(subset.columns) == 1:
        values = [_normalize_value(item) for item in subset.iloc[:, 0].tolist()]
        year_diff = _try_year_difference(values, question)
        if year_diff is not None:
            return {"out_1": year_diff}
        if len(values) == 1:
            return {"out_1": values[0]}
        return {"out_1": ", ".join(values)}

    numeric_evidence = _format_numeric_evidence(subset)
    if numeric_evidence is not None:
        return {"out_1": numeric_evidence}

    grouped_evidence = _format_grouped_evidence(subset, question)
    if grouped_evidence is not None:
        return {"out_1": grouped_evidence}

    primary_column = _choose_primary_answer_column(subset, question)
    if primary_column is not None:
        values = [
            _normalize_value(value)
            for value in subset[primary_column].tolist()
            if _normalize_value(value) not in {"None", ""}
        ]
        if values:
            if len(values) == 1:
                return {"out_1": values[0]}
            return {"out_1": ", ".join(values)}

    preview_rows = subset.to_dict(orient="records")
    prefix = f"Question: {question}. " if question else ""
    return {"out_1": f"{prefix}Evidence: {preview_rows}"}
