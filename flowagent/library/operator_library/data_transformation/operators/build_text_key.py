from __future__ import annotations

import re
from typing import Dict, List, Optional

import pandas as pd


def execute(
    df: pd.DataFrame,
    columns: List[str],
    into: str,
    prefix_lengths: Optional[List[Optional[int]]] = None,
    separator: str = "",
    lowercase: bool = True,
    alphanumeric_only: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Compose a deterministic text key from ordered source columns."""
    if df is None:
        raise ValueError("build_text_key requires an input DataFrame")
    missing = [name for name in columns if name not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    limits = list(prefix_lengths or [None] * len(columns))
    if len(limits) != len(columns):
        raise ValueError("prefix_lengths must align one-to-one with columns")
    pieces = []
    for name, limit in zip(columns, limits):
        values = df[name].fillna("").astype(str).str.strip()
        # FlowDSL list literals can preserve a nested null token as the string
        # "null".  Standard null spellings mean no truncation, consistent
        # with the public Optional[int] parameter contract.
        has_limit = limit is not None and str(limit).strip().lower() not in {
            "",
            "null",
            "none",
        }
        if has_limit:
            values = values.str.slice(0, int(limit))
        pieces.append(values)
    combined = pieces[0]
    for values in pieces[1:]:
        combined = combined + str(separator) + values
    if lowercase:
        combined = combined.str.lower()
    if alphanumeric_only:
        combined = combined.map(lambda value: re.sub(r"[^a-z0-9]+", "", value))
    result = df.copy()
    result[str(into)] = combined
    return {"out_1": result}
