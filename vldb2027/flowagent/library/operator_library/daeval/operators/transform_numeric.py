import numpy as np
import pandas as pd


def execute(df: pd.DataFrame, col: str, new_col: str, operation: str, offset: float = 0.0, factor: float = 1.0):
    if not new_col.strip() or new_col in df:
        raise ValueError("Expected a fresh output column")
    x = pd.to_numeric(df[col], errors="raise").astype(float) + offset
    operations = {"log10": np.log10, "ln": np.log, "sqrt": np.sqrt, "abs": np.abs,
                  "square": np.square, "scale": lambda v: v}
    if operation not in operations:
        raise ValueError("Unsupported numeric operation")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = operations[operation](x) * factor
    return {"out_1": df.assign(**{new_col: result.where(np.isfinite(result))})}
