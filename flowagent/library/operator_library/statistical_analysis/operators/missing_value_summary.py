import pandas as pd


def execute(df: pd.DataFrame, columns: list[str]):
    if not len(df):
        raise ValueError("Missing-value percentage is undefined for an empty table")
    rows = []
    for col in columns:
        values = df[col]
        missing = values.isna() | values.astype(str).str.strip().eq("")
        rows.append({"column": col, "missing_count": int(missing.sum()),
                     "total_count": len(df), "missing_percentage": float(missing.mean() * 100)})
    return {"out_1": pd.DataFrame(rows)}
