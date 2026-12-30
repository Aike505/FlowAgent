from __future__ import annotations

from typing import Dict

import pandas as pd


def execute(
    df: pd.DataFrame,
    vote_col: str,
    rating_col: str,
    quantile: float,
    threshold_col: str = "min_votes_threshold",
    mean_col: str = "mean_vote",
) -> Dict[str, pd.DataFrame]:
    """Compute the threshold and global-rating mean used by weighted rating."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("rating_formula_constants requires a pandas DataFrame")
    missing = [col for col in (vote_col, rating_col) if col not in df.columns]
    if missing:
        raise KeyError(f"rating_formula_constants is missing columns: {missing}")
    q = float(quantile)
    if not 0.0 <= q <= 1.0:
        raise ValueError("quantile must be in the closed interval [0, 1]")
    votes = pd.to_numeric(df[vote_col], errors="coerce")
    ratings = pd.to_numeric(df[rating_col], errors="coerce")
    return {
        "out_1": pd.DataFrame(
            [
                {
                    str(threshold_col): float(votes.quantile(q, interpolation="linear")),
                    str(mean_col): float(ratings.mean()),
                }
            ]
        )
    }
