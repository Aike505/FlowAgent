import pandas as pd


def execute(df: pd.DataFrame, col: str, new_col: str, mode: str):
    """Preserve order and missing values. A zero denominator has no return."""
    if new_col in df or not new_col.strip():
        raise ValueError("Specify a fresh output column")
    series = pd.to_numeric(df[col], errors="raise")
    previous = series.shift()
    change = series - previous
    if mode in ("percent", "fraction"):
        change = change / previous.mask(previous.eq(0))
        if mode == "percent":
            change *= 100
    elif mode != "difference":
        raise ValueError("Expected percent, fraction or difference")
    return {"out_1": df.assign(**{new_col: change})}
