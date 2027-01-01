"""Observed statistics needed by the five StatQA task families, not target answers."""
from __future__ import annotations

import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy import stats

STATISTICAL_TASKS = ("descriptive_statistics", "correlation", "contingency_table",
                     "distribution_test", "variance_test")


def _numeric(series):
    return (pd.api.types.is_numeric_dtype(series.dtype)
            and not pd.api.types.is_complex_dtype(series.dtype))


def _valid(series):
    mask = series.notna()
    if _numeric(series):
        mask &= np.isfinite(series.to_numpy(dtype=float, na_value=np.nan))
    return mask


def _statqa_type(series):
    """Fallback only; public StatQA column metadata takes precedence."""
    if not len(series):
        return "unknown"
    try:
        ratio = series.nunique() / len(series)
    except TypeError:
        return "unknown"
    if ratio < 0.2:
        return "categorical"
    return "quantitative" if _numeric(series) else "other"


def _sample_flags(series, *, variance=False, distribution=False):
    if not _numeric(series):
        return {}
    x = series.dropna().to_numpy(dtype=float)
    finite = bool(np.isfinite(x).all())
    flags = {"zero_std": bool(np.std(x) == 0) if len(x) and finite else None}
    if distribution:
        flags["near_zero_sample_std"] = bool(np.std(x, ddof=1) < 1e-8) if len(x) >= 2 and finite else None
    if variance:
        flags.update(has_nonpositive=bool((x <= 0).any()), has_infinite=bool(np.isinf(x).any()))
        normal = None
        if len(x) >= 3 and finite and not flags["zero_std"]:
            result = stats.anderson(x, dist="norm")
            index = next((i for i, level in enumerate(result.significance_level) if level == 5), None)
            if index is not None and np.isfinite(result.statistic):
                normal = bool(result.statistic < result.critical_values[index])
        flags["anderson_darling_normality_5pct"] = normal
    return flags


def get_column_statistics(frame, fields=None, *, task=None):
    """Additional evidence, keyed by column; use StatQA's type heuristic only as a fallback."""
    if task not in STATISTICAL_TASKS:
        return {}
    selected = list(dict.fromkeys(fields if fields else frame.columns))
    result = {}
    for name in selected:
        if name not in frame.columns or not isinstance(frame[name], pd.Series):
            continue
        series = frame[name]
        col = {"statqa_type_fallback": _statqa_type(series), "n_valid": int(_valid(series).sum())}
        if task == "distribution_test":
            if _numeric(series):
                col["raw_unique_count"] = int(len(series.unique()))
            col.update(_sample_flags(series, distribution=True))
        result[str(name)] = col
    return result


def _contingency(a, b):
    observed = pd.crosstab(a, b).to_numpy()
    detail = {"table_shape": list(observed.shape)}
    if observed.size and observed.sum():
        expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / observed.sum()
        # Keep full precision for threshold checks in the selection prompt.
        detail.update(min_expected_count=float(expected.min()),
                      fraction_expected_below_5=float((expected < 5).mean()))
    return detail


def get_task_statistics(frame, task, fields, *, group_field=None):
    """Compute only evidence for the current step on the actual input table."""
    fields = list(dict.fromkeys(fields or []))
    if task not in STATISTICAL_TASKS or not fields or any(
        name not in frame.columns or not isinstance(frame[name], pd.Series) for name in fields
    ):
        return {}
    if task == "correlation" and len(fields) in (2, 3):
        data = frame[fields].dropna()
        mask = np.logical_and.reduce([_valid(frame[name]).to_numpy() for name in fields])
        return {"task": task, "columns": fields, "input_row_count": len(frame),
                "paired_count": int(mask.sum()), "joint_nonmissing_count": len(data),
                "joint_columns": {name: {"unique": int(data[name].nunique()),
                                          **_sample_flags(data[name])} for name in fields}}
    if task == "contingency_table" and len(fields) in (2, 3):
        if len(fields) == 3 and group_field not in fields:
            return {"task": task, "columns": fields, "strata": "unknown"}
        targets = [name for name in fields if name != group_field] if len(fields) == 3 else fields
        a, b = (frame[name] for name in targets)
        mask = _valid(a) & _valid(b)
        evidence = {"task": task, "columns": fields, "paired_count": int(mask.sum()),
                    **_contingency(a[mask], b[mask])}
        if len(fields) == 3:
            strata = frame.groupby(group_field, observed=True)
            evidence.update(strata_field=group_field,
                            category_counts={name: int(frame[name].nunique()) for name in fields},
                            strata_table_shapes=[_contingency(group[targets[0]], group[targets[1]])["table_shape"]
                                                 for _, group in strata])
        return evidence
    if task == "variance_test" and len(fields) == 2:
        if group_field in fields:
            value_field = next(name for name in fields if name != group_field)
            groups = frame.dropna(subset=[value_field, group_field]).groupby(group_field, observed=True)[value_field]
            samples = [{"group": str(name), "n": len(sample), **_sample_flags(sample, variance=True)}
                       for name, sample in groups]
            return {"task": task, "columns": fields, "group_field": group_field,
                    "n_groups": len(samples),
                    "min_group_n": min((s["n"] for s in samples), default=None),
                    "max_group_n": max((s["n"] for s in samples), default=None),
                    "samples": samples}
        data = frame[fields].dropna()
        return {"task": task, "columns": fields, "paired_count": len(data),
                "samples": {name: {"n": len(data), **_sample_flags(data[name], variance=True)} for name in fields}}
    return {}


@lru_cache(maxsize=1)
def _knowledge():
    return json.loads(Path(__file__).with_name("statistical_knowledge.json").read_text(encoding="utf-8"))


def get_statistical_knowledge(task):
    """Return only the requested StatQA task's knowledge."""
    text = _knowledge()["tasks"].get(task, "")
    if not text:
        return ""
    return (text + "\nThese are StatQA benchmark conventions, not universal restrictions. "
            "Prefer public column metadata over statqa_type_fallback; the fallback uses unique nonmissing "
            "count / total rows < 0.2 for categorical, otherwise numeric for quantitative, else other. "
            "Unknown evidence is not a passed check. Preserve explicitly requested methods outside "
            "method-selection tasks. Do not precompute target statistics or test outcomes for selection.")
