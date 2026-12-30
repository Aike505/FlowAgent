import numpy as np
import pandas as pd


def execute(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42, new_col: str = "is_train"):
    from sklearn.model_selection import train_test_split
    train, test = train_test_split(np.arange(len(df)), test_size=test_size, random_state=random_state)
    result = df.copy()
    membership = np.zeros(len(df), dtype=bool)
    membership[train] = True
    result[new_col] = membership
    return {"out_1": result}
