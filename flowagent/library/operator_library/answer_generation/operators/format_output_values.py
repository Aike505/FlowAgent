"""Restricted presentation glue for already computed results, never analysis."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from numbers import Number
import re
from typing import Optional, Sequence

import pandas as pd


def execute(df: pd.DataFrame, columns: Sequence[str], decimals: Optional[int] = None,
            representation: str = "fixed") -> dict[str, pd.DataFrame]:
    """Preserve rows/schema; format only explicitly selected output cells.

    No expressions, aggregation, filtering, scaling, inference or code execution.
    Fixed uses decimal half-even rounding and preserves trailing zeros.
    Integer casts reject fractional values unless decimals=0 explicitly rounds.
    """
    if not isinstance(df, pd.DataFrame) or not df.columns.is_unique:
        raise ValueError("format_output_values requires a table with unique columns")
    if isinstance(columns, str) or not columns:
        raise ValueError("Explicit output columns are required")
    if decimals is not None and (type(decimals) is not int or not 0 <= decimals <= 15):
        raise ValueError("decimals must be an integer between 0 and 15")
    if representation not in {"fixed", "number", "string", "integer"}:
        raise ValueError("Unsupported presentation representation")
    if representation == "fixed" and decimals is None:
        raise ValueError("fixed representation requires explicit decimals")
    if representation == "integer" and decimals not in {None, 0}:
        raise ValueError("integer presentation permits only decimals=0")
    missing = set(columns) - set(df.columns)
    if missing:
        raise KeyError(f"Output columns not found: {sorted(missing)}")

    def present(value):
        if value is None or value is pd.NA:
            return value
        if representation == "string":
            return str(value)
        parsed_text = isinstance(value, str) and representation in {"number", "integer"}
        if parsed_text:
            if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value.strip()):
                raise ValueError("Numeric presentation casts require a numeric literal")
            value = Decimal(value.strip())
        # Keep labels and booleans intact; do not parse numeric-looking IDs.
        if isinstance(value, bool) or not isinstance(value, (Number, Decimal)):
            return value
        number = Decimal(str(value))
        if not number.is_finite():
            raise ValueError("Non-finite output values cannot be formatted")
        with localcontext() as ctx:
            ctx.prec = max(34, len(number.as_tuple().digits) + abs(number.adjusted()) + 20)
            rounded = number.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_EVEN) if decimals is not None else number
        if representation == "fixed":
            return format(rounded, f".{decimals}f")
        if representation == "integer":
            if rounded != rounded.to_integral_value():
                raise ValueError("Integer presentation cannot silently truncate a fractional value")
            return int(rounded)
        return float(rounded) if decimals is not None or parsed_text else value

    result = df.copy(deep=True)
    for column in dict.fromkeys(columns):
        result[column] = pd.Series([present(value) for value in result[column]], index=result.index, dtype=object)
    return {"out_1": result}
