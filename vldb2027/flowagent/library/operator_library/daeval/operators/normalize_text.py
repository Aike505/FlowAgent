import pandas as pd


def execute(df: pd.DataFrame, columns: list, casefold: bool = True):
    result = df.copy()
    for col in columns:
        s = df[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        result[col] = s.str.casefold() if casefold else s
    return {"out_1": result}
