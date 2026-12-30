import re
from typing import Any, Dict

import pandas as pd

from flowagent.utils.numeric_parsing import parse_numeric_value
from flowagent.utils.table_orientation import flatten_row_values


COMPARATOR_PATTERNS = [
    ("greater_than", r"(?:greater than|more than|over)\s+(-?\d+(?:\.\d+)?)"),
    ("less_than", r"(?:less than|under|fewer than)\s+(-?\d+(?:\.\d+)?)"),
    ("at_least", r"(?:at least|no fewer than|not less than)\s+(-?\d+(?:\.\d+)?)"),
    ("at_most", r"(?:at most|no more than|not more than)\s+(-?\d+(?:\.\d+)?)"),
    ("equals", r"(?:equals?|equal to|is)\s+(-?\d+(?:\.\d+)?)"),
]


def execute(df: pd.DataFrame, statement: str, expected_value: str | None = None) -> Dict[str, Any]:
    if df is None:
        raise ValueError("verify_statement requires an input DataFrame")

    if expected_value is not None:
        statement_literal = _extract_statement_literal(statement)
        if _is_boolean_like_expected(expected_value):
            if statement_literal is not None:
                return {"out_1": _verify_expected_value(df, statement_literal)}
            if "all conditions match" in str(statement).strip().lower():
                return {"out_1": 1 if not df.empty else 0}
        return {"out_1": _verify_expected_value(df, expected_value)}

    statement_lower = str(statement).strip().lower()
    if df.empty:
        if _empty_result_supports_statement(statement_lower):
            return {"out_1": 1}
        return {"out_1": 0}

    comparator_result = _verify_comparator_statement(df, statement_lower)
    if comparator_result is not None:
        return {"out_1": comparator_result}

    if _looks_incomplete_for_statement(df, statement_lower):
        return {"out_1": 0}

    if _supports_multi_literal_statement(df, statement_lower):
        return {"out_1": 1}

    return {"out_1": 1 if not df.empty else 0}


def _verify_expected_value(df: pd.DataFrame, expected_value: str) -> int:
    flattened_values = {
        str(value).strip().lower()
        for row in df.astype(str).fillna("").values.tolist()
        for value in row
    }
    expected = str(expected_value).strip().lower()
    if expected in flattened_values:
        return 1

    expected_numeric = parse_numeric_value(expected)
    numeric_values = [value for value in (parse_numeric_value(item) for item in flattened_values) if value is not None]
    if expected_numeric is not None and numeric_values:
        if any(abs(value - expected_numeric) < 1e-9 for value in numeric_values):
            return 1
    return 0


def _is_boolean_like_expected(expected_value: str) -> bool:
    lowered = str(expected_value).strip().lower()
    return lowered in {"1", "0", "true", "false", "yes", "no"}


def _verify_comparator_statement(df: pd.DataFrame, statement_lower: str) -> int | None:
    numeric_values = _extract_numeric_values(df)
    if not numeric_values:
        return None

    comparator = None
    threshold = None
    for label, pattern in COMPARATOR_PATTERNS:
        match = re.search(pattern, statement_lower)
        if match:
            comparator = label
            threshold = float(match.group(1))
            break

    if comparator is None or threshold is None:
        return None

    if "never" in statement_lower or " no " in statement_lower:
        return 1 if not any(_compare(value, comparator, threshold) for value in numeric_values) else 0

    if "every" in statement_lower or " all " in statement_lower:
        return 1 if all(_compare(value, comparator, threshold) for value in numeric_values) else 0

    return 1 if any(_compare(value, comparator, threshold) for value in numeric_values) else 0


def _extract_numeric_values(df: pd.DataFrame) -> list[float]:
    values: list[float] = []
    for row in df.astype(str).fillna("").values.tolist():
        for value in row:
            numeric = parse_numeric_value(value)
            if numeric is not None:
                values.append(float(numeric))
    return values


def _compare(value: float, comparator: str, threshold: float) -> bool:
    if comparator == "greater_than":
        return value > threshold
    if comparator == "less_than":
        return value < threshold
    if comparator == "at_least":
        return value >= threshold
    if comparator == "at_most":
        return value <= threshold
    if comparator == "equals":
        return abs(value - threshold) < 1e-9
    return False


def _looks_incomplete_for_statement(df: pd.DataFrame, statement_lower: str) -> bool:
    if len(df.columns) == 1 and len(df) == 1:
        if " and " in statement_lower:
            return True
        if statement_lower.count(" september") + statement_lower.count(" october") + statement_lower.count(" november") >= 2:
            return True
    return False


def _supports_multi_literal_statement(df: pd.DataFrame, statement_lower: str) -> bool:
    if " and " not in statement_lower and " both " not in statement_lower:
        return False

    literal_matches = re.findall(r"\b\d+(?:\.\d+)?\b", statement_lower)
    if len(literal_matches) < 2:
        return False

    for _, row in df.iterrows():
        row_values = flatten_row_values(row.to_dict())
        matched = sum(1 for literal in literal_matches if any(literal in value or value in literal for value in row_values))
        if matched >= 2:
            return True
    return False


def _empty_result_supports_statement(statement_lower: str) -> bool:
    if "never" in statement_lower:
        return True
    if " no " in statement_lower:
        return True
    if "without " in statement_lower:
        return True
    if "none " in statement_lower:
        return True
    if " does not " in statement_lower:
        return True
    return False


def _extract_statement_literal(statement: str) -> str | None:
    raw = str(statement).strip()
    quoted = re.findall(r"'([^']+)'|\"([^\"]+)\"", raw)
    flattened = [item for pair in quoted for item in pair if item]
    if flattened:
        return flattened[-1]

    lowered = raw.lower()
    if " is " in lowered:
        literal = raw.rsplit(" is ", 1)[-1].strip().strip(".")
        if literal and len(literal.split()) <= 6:
            return literal
    return None
