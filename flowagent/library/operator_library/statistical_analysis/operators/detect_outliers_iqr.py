import pandas as pd


def execute(df: pd.DataFrame, col: str, multiplier: float = 1.5, group_cols: list[str] | None = None):
    if multiplier < 0:
        raise ValueError("IQR multiplier must be nonnegative")
    values = pd.to_numeric(df[col], errors="coerce")
    if group_cols:
        groups = values.groupby([df[key] for key in group_cols], dropna=False)
        q1 = groups.transform(lambda series: series.quantile(0.25))
        q3 = groups.transform(lambda series: series.quantile(0.75))
    else:
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
    result = df.copy()
    result["q1"], result["q3"], result["iqr"] = q1, q3, iqr
    result["iqr_lower"], result["iqr_upper"] = lower, upper
    result["is_outlier"] = ((values < lower) | (values > upper)).astype("boolean").mask(values.isna())
    return {"out_1": result}
