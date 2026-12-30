from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


def execute(
    df: pd.DataFrame,
    reference_df: pd.DataFrame,
    vote_col: str,
    rating_col: str,
    quantile: Optional[float] = None,
    new_col: str = "weighted_rating",
    minimum_votes_col: str = "",
    global_mean_col: str = "",
) -> Dict[str, pd.DataFrame]:
    """Add a declared Bayesian weighted-rating score to candidate rows."""
    if not isinstance(df, pd.DataFrame) or not isinstance(reference_df, pd.DataFrame):
        raise TypeError("weighted_rating requires candidate and reference DataFrames")
    candidate_missing = [col for col in (vote_col, rating_col) if col not in df.columns]
    if candidate_missing:
        raise KeyError(f"weighted_rating candidate table is missing columns: {candidate_missing}")
    if minimum_votes_col and global_mean_col:
        missing = [
            col
            for col in (minimum_votes_col, global_mean_col)
            if col not in reference_df.columns
        ]
        if missing or len(reference_df) != 1:
            raise ValueError(
                "weighted_rating constants table must contain exactly one row and "
                f"columns {minimum_votes_col!r}, {global_mean_col!r}"
            )
        minimum_votes = float(reference_df.iloc[0][minimum_votes_col])
        global_mean = float(reference_df.iloc[0][global_mean_col])
    else:
        if quantile is None:
            raise ValueError(
                "quantile is required when a one-row constants table is not supplied"
            )
        q = float(quantile)
        if not 0.0 <= q <= 1.0:
            raise ValueError("quantile must be in the closed interval [0, 1]")
        missing = [col for col in (vote_col, rating_col) if col not in reference_df.columns]
        if missing:
            raise KeyError(f"weighted_rating reference table is missing columns: {missing}")
        reference_votes = pd.to_numeric(reference_df[vote_col], errors="coerce")
        reference_ratings = pd.to_numeric(reference_df[rating_col], errors="coerce")
        if reference_votes.dropna().empty or reference_ratings.dropna().empty:
            raise ValueError("weighted_rating reference columns must contain numeric values")
        minimum_votes = float(reference_votes.quantile(q, interpolation="linear"))
        global_mean = float(reference_ratings.mean())
    votes = pd.to_numeric(df[vote_col], errors="coerce")
    ratings = pd.to_numeric(df[rating_col], errors="coerce")
    denominator = votes + minimum_votes
    result = df.copy()
    result[str(new_col)] = (
        (votes / denominator) * ratings
        + (minimum_votes / denominator) * global_mean
    )
    return {"out_1": result}
