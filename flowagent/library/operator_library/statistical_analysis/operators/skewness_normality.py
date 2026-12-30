import pandas as pd
from scipy.stats import skew


def execute(df: pd.DataFrame, col: str, lower: float, upper: float,
            inclusive: bool = False, bias: bool = False):
    if lower >= upper:
        raise ValueError("lower must be less than upper")
    values = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(values) < 3 or values.nunique() < 2:
        raise ValueError("Skewness requires at least three observations with nonzero variance")
    value = float(skew(values, bias=bias))
    normal = lower <= value <= upper if inclusive else lower < value < upper
    return {"out_1": pd.DataFrame([{"skewness": value, "is_normal": bool(normal),
        "decision": "Normal" if normal else "Not Normal", "lower": lower, "upper": upper,
        "inclusive": inclusive, "bias": bias}])}
