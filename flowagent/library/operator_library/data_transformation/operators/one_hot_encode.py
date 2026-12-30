import pandas as pd


def execute(df: pd.DataFrame, columns: list[str], drop_first: bool = False, drop_original: bool = False):
    encoded = pd.get_dummies(df[columns], columns=columns, drop_first=drop_first, dtype=int)
    base = df.drop(columns=columns) if drop_original else df.copy()
    if set(encoded.columns) & set(base.columns):
        raise ValueError("One-hot output names collide with existing columns")
    return {"out_1": pd.concat([base, encoded], axis=1)}
