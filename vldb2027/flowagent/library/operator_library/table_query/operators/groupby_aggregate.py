from typing import Dict, List, Optional

import pandas as pd


def execute(
    df: pd.DataFrame,
    group_cols: List[str],
    agg_dict: Dict[str, str | List[str]],
    output_aliases: Optional[Dict[str, str]] = None,
    ddof: int = 1,
) -> Dict[str, pd.DataFrame]:
    if df is None:
        raise ValueError("groupby_aggregate requires an input DataFrame")
    if not group_cols:
        raise ValueError("groupby_aggregate requires at least one group column")
    if type(ddof) is not int or ddof < 0:
        raise ValueError("ddof must be a nonnegative integer")
    if agg_dict is None:
        agg_dict = {}

    missing_group_cols = [column for column in group_cols if column not in df.columns]
    if missing_group_cols:
        raise ValueError(f"Grouping columns not found in DataFrame: {missing_group_cols}")

    missing_agg_cols = [column for column in agg_dict if column not in df.columns]
    unsupported_missing = [
        column for column in missing_agg_cols if str(agg_dict.get(column, "")).lower() != "count"
    ]
    if unsupported_missing:
        raise ValueError(f"Aggregate columns not found in DataFrame: {unsupported_missing}")

    # 数值聚合可解析有同名中位数列验证的区间文本；无法验证时仍按严格转换报错。
    numeric_aggregates = {"mean", "median", "std", "var", "sum"}
    for column, functions in agg_dict.items():
        names = functions if isinstance(functions, list) else [functions]
        if (column in df.columns and f"{column}_median" in df.columns
                and any(str(name).lower() in numeric_aggregates for name in names)
                and not pd.api.types.is_numeric_dtype(df[column])):
            from flowagent.utils.data_utils import numeric_with_verified_intervals
            df = df.copy()
            df[column] = numeric_with_verified_intervals(df, column, errors="raise")

    normalized_agg_dict = {}
    multi_aggregation = any(isinstance(value, list) for value in agg_dict.values())
    count_aliases = {}
    built_in_aliases = {}
    for column, agg_func in agg_dict.items():
        if isinstance(agg_func, list):
            if not agg_func or any(not isinstance(name, str) for name in agg_func):
                raise ValueError("Aggregate lists require explicit function names")
            normalized_agg_dict[column] = [(name, (lambda values: values.std(ddof=ddof)) if name == "std" else name)
                                           for name in agg_func]
            continue
        agg_name = str(agg_func).lower()
        if agg_name in {"unique_count", "nunique"}:
            normalized_agg_dict[column] = "nunique"
            if column not in (output_aliases or {}):
                built_in_aliases[column] = "unique_count" if len(agg_dict) == 1 else f"{column}_unique_count"
            continue
        if agg_name == "count" and column not in df.columns:
            count_aliases[column] = column
            continue
        if agg_name == "count" and column in group_cols:
            count_aliases[column] = column
            continue
        if agg_name == "std":
            std_fn = lambda values: values.std(ddof=ddof)
            normalized_agg_dict[column] = [("std", std_fn)] if multi_aggregation else std_fn
        else:
            normalized_agg_dict[column] = agg_func

    if normalized_agg_dict:
        grouped = df.groupby(group_cols, observed=True, dropna=False).agg(normalized_agg_dict)
        if isinstance(grouped.columns, pd.MultiIndex):
            grouped.columns = ["_".join(str(part) for part in name) for name in grouped.columns]
            if not grouped.columns.is_unique:
                raise ValueError("Multiple aggregate output names must be unique")
    else:
        grouped = pd.DataFrame(
            index=df.groupby(group_cols, observed=True, dropna=False).size().index
        )

    if normalized_agg_dict:
        renamed_columns = {}
        for column, agg_func in normalized_agg_dict.items():
            agg_name = str(agg_func).lower()
            if agg_name != "count":
                continue
            if column in (output_aliases or {}):
                continue
            if len(normalized_agg_dict) == 1 and "count" not in grouped.columns:
                renamed_columns[column] = "count"
            else:
                alias = f"{column}_{agg_name}"
                if alias not in grouped.columns:
                    renamed_columns[column] = alias
        if renamed_columns:
            grouped = grouped.rename(columns=renamed_columns)

        rename_custom = {column: alias for column, alias in built_in_aliases.items() if column in grouped.columns}
        if rename_custom:
            grouped = grouped.rename(columns=rename_custom)

    if count_aliases:
        group_sizes = df.groupby(group_cols, observed=True, dropna=False).size()
        for alias in count_aliases:
            target_alias = alias if alias not in group_cols else "count"
            suffix = 2
            while target_alias in grouped.columns:
                target_alias = f"{target_alias}_{suffix}"
                suffix += 1
            grouped[target_alias] = group_sizes

    if not normalized_agg_dict and not count_aliases:
        grouped["count"] = df.groupby(
            group_cols, observed=True, dropna=False
        ).size()

    grouped = grouped.reset_index()
    aliases = dict(output_aliases or {})
    invalid_aliases = sorted(set(aliases) - set(grouped.columns))
    if invalid_aliases:
        raise KeyError(f"Output alias source columns not found: {invalid_aliases}")
    if aliases:
        grouped = grouped.rename(columns=aliases)
    return {"out_1": grouped}
