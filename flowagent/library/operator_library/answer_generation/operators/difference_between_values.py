from typing import Any, Dict

import pandas as pd

from flowagent.utils.numeric_parsing import parse_numeric_value


def _to_numeric(value: Any) -> float:
    numeric = parse_numeric_value(value)
    if numeric is None:
        raise ValueError(f"Could not parse numeric value from: {value}")
    return float(numeric)


def _extract_value(source: Any, col: str | None = None, row_index: int = 0) -> Any:
    if isinstance(source, dict) and "out_1" in source:
        source = source["out_1"]

    if isinstance(source, pd.DataFrame):
        if source.empty:
            raise ValueError("difference_between_values received an empty DataFrame input")

        row_index = int(row_index)
        if col is None:
            if len(source.columns) != 1:
                raise KeyError("Column must be specified when the DataFrame has multiple columns")
            col = source.columns[0]
        if col not in source.columns:
            if len(source.columns) == 1:
                col = source.columns[0]
            else:
                raise KeyError(f"Column not found: {col}")
        return source.iloc[row_index][col]

    return source


def _normalize_output(value: float, unit: str) -> str:
    if float(value).is_integer():
        text = str(int(value))
    else:
        text = str(float(value))
    return f"{text} {unit}".strip()


def execute(
    left: Any,
    right: Any,
    left_col: str | None = None,
    right_col: str | None = None,
    left_row_index: int = 0,
    right_row_index: int = 0,
    absolute: bool = False,
    unit: str = "",
) -> Dict[str, str]:
    left_value = _to_numeric(_extract_value(left, col=left_col, row_index=left_row_index))
    right_value = _to_numeric(_extract_value(right, col=right_col, row_index=right_row_index))

    diff = left_value - right_value
    if absolute:
        diff = abs(diff)

    return {"out_1": _normalize_output(diff, unit)}
