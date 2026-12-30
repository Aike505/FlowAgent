from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd


def execute(
    df: pd.DataFrame,
    date_col: str,
    frequency: str,
    group_cols: List[str],
    period_col: str,
    output_fields: List[str],
    aggregate_specs: Dict[str, Dict[str, Any]],
    output_date_col: str = "Date",
    date_format: str = "%d/%m/%Y",
) -> Dict[str, pd.DataFrame]:
    """Aggregate rows by calendar month, quarter, or anchored Sunday week."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("time_period_aggregate requires a pandas DataFrame")
    required = [date_col, *group_cols]
    required.extend(str(spec.get("source")) for spec in aggregate_specs.values())
    missing = sorted({column for column in required if column not in df.columns})
    if missing:
        raise KeyError(f"Columns not found: {missing}")

    working = df.copy()
    dates = pd.to_datetime(working[date_col], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"Column {date_col!r} contains unparseable dates")
    normalized = str(frequency).strip().lower()
    if normalized == "month":
        period = dates.dt.month.astype("int64")
        starts = dates.dt.to_period("M").dt.start_time
    elif normalized == "quarter":
        period = dates.dt.quarter.astype("int64")
        starts = dates.dt.to_period("Q").dt.start_time
    elif normalized == "week":
        year_start = pd.to_datetime(dates.dt.year.astype(str) + "-01-01")
        first_sunday = year_start + pd.to_timedelta(
            (6 - year_start.dt.weekday) % 7, unit="D"
        )
        before = dates < first_sunday
        elapsed_weeks = ((dates - first_sunday).dt.days // 7).clip(lower=0)
        period = (elapsed_weeks + 2).where(~before, 1).astype("int64")
        starts = (first_sunday + pd.to_timedelta(elapsed_weeks * 7, unit="D")).where(
            ~before, year_start
        )
    else:
        raise ValueError("frequency must be month, quarter, or week")

    internal_start = "__period_start__"
    working[period_col] = period
    working[internal_start] = starts
    named_aggs = {
        output: pd.NamedAgg(column=str(spec["source"]), aggfunc=str(spec["agg"]))
        for output, spec in aggregate_specs.items()
    }
    grouped = (
        working.groupby([*group_cols, period_col, internal_start], observed=False)
        .agg(**named_aggs)
        .reset_index()
    )
    for output, spec in aggregate_specs.items():
        if spec.get("decimals") is not None:
            import warnings
            warnings.warn("aggregate_specs.decimals is deprecated and ignored; use terminal format_output_values", DeprecationWarning, stacklevel=2)
        if spec.get("as_integer") and grouped[output].notna().all():
            if not grouped[output].eq(grouped[output].astype("int64")).all():
                raise ValueError("as_integer cannot truncate fractional statistics; use terminal presentation")
            grouped[output] = grouped[output].astype("int64")
    grouped[output_date_col] = grouped.pop(internal_start).dt.strftime(date_format)
    missing_outputs = [field for field in output_fields if field not in grouped.columns]
    if missing_outputs:
        raise KeyError(f"Requested output fields were not produced: {missing_outputs}")
    return {"out_1": grouped.loc[:, output_fields].copy()}
