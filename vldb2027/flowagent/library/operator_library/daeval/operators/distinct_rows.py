import pandas as pd


def execute(df: pd.DataFrame, columns: list = None):
    if columns == []:
        raise ValueError("Empty deduplication key")
    return {"out_1": df.drop_duplicates(subset=columns, keep="first").reset_index(drop=True)}
