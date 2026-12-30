"""Explicit numeric parsing; preserve point estimates before bracketed intervals."""
import re
import pandas as pd


def execute(df: pd.DataFrame, columns: list[str], dtype: str = "float", errors: str = "raise", new_col: str = None):
    if dtype not in {"float", "Int64"} or errors not in {"raise", "coerce"}:
        raise ValueError("dtype must be float/Int64 and errors must be raise/coerce")
    result = df.copy()
    if new_col and len(columns) != 1:
        raise ValueError("new_col requires exactly one source column")
    for col in columns:
        def parse(value):
            if pd.isna(value) or str(value).strip().lower() in {"", "null", "none", "nan"}:
                return float("nan")
            text = str(value).strip().replace(",", "")
            point = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*\[[^\]]+\]", text)
            return point.group(1) if point else text
        numeric = pd.to_numeric(result[col].map(parse), errors=errors)
        result[new_col or col] = numeric.astype(dtype)
    return {"out_1": result}
