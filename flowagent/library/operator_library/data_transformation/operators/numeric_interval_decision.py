import pandas as pd


def execute(df: pd.DataFrame, col: str, lower: float, upper: float,
            inclusive: bool = False, new_col: str = "is_normal",
            true_label: str = "Normal", false_label: str = "Not Normal"):
    if lower >= upper:
        raise ValueError("lower must be less than upper")
    values = pd.to_numeric(df[col], errors="raise")
    decision = values.between(lower, upper, inclusive="both" if inclusive else "neither")
    result = df.copy()
    result[new_col] = decision.astype("boolean").mask(values.isna())
    result["decision"] = decision.map({True: true_label, False: false_label}).mask(values.isna())
    return {"out_1": result}
