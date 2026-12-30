import pandas as pd


def execute(df: pd.DataFrame, col: str, lower: float = None, upper: float = None,
            inclusive: bool = False, new_col: str = "is_normal",
            true_label: str = "Normal", false_label: str = "Not Normal"):
    if lower is None and upper is None:
        raise ValueError("At least one interval bound is required")
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError("lower must be less than upper")
    values = pd.to_numeric(df[col], errors="raise")
    decision = values.notna()
    if lower is not None:
        decision &= values.ge(lower) if inclusive else values.gt(lower)
    if upper is not None:
        decision &= values.le(upper) if inclusive else values.lt(upper)
    result = df.copy()
    result[new_col] = decision.astype("boolean").mask(values.isna())
    result["decision"] = decision.map({True: true_label, False: false_label}).mask(values.isna())
    return {"out_1": result}
