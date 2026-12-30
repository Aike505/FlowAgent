"""Transform a table using an independently computed scalar evidence artifact."""
import numpy as np
import pandas as pd


def execute(left: pd.DataFrame, right: pd.DataFrame, col: str,
            condition_col: str = "p_value", threshold: float = 0.05,
            operation: str = "log", new_col: str | None = None):
    if len(right) != 1 or condition_col not in right:
        raise ValueError("Conditional transformation requires one scalar evidence row")
    value = float(right[condition_col].iloc[0])
    if not np.isfinite(value):
        raise ValueError("Conditional evidence must be finite")
    if operation not in {"log", "sqrt", "identity"}:
        raise ValueError("operation must be log/sqrt/identity")
    result = left.copy()
    numeric = pd.to_numeric(left[col], errors="raise")
    transformed = numeric
    if value < threshold:
        if operation == "log":
            if (numeric.dropna() <= 0).any():
                raise ValueError("Natural log requires strictly positive nonmissing values")
            transformed = np.log(numeric)
        elif operation == "sqrt":
            if (numeric.dropna() < 0).any():
                raise ValueError("Square root requires nonnegative values")
            transformed = np.sqrt(numeric)
    result[new_col or col] = transformed
    return {"out_1": result}
