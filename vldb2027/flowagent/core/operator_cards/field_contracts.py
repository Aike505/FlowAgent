"""Exact, documented aliases for statistic evidence fields (never fuzzy columns)."""
import re


def metric_key(field):
    key = re.sub(r"[^a-z0-9]", "", str(field).lower())
    return {"stddev": "std", "standarddeviation": "std", "stdev": "std",
            "q25": "q1", "25": "q1", "q50": "median", "50": "median", "q75": "q3", "75": "q3",
            "skewness": "skew", "skewnessvalue": "skew", "msevalue": "mse", "msescore": "mse",
            "rmsescore": "rmse", "meansquarederror": "mse", "rootmeansquarederror": "rmse",
            "accuracy": "predictionaccuracy", "accuracyscore": "predictionaccuracy"}.get(key, key)


def resolve_metric_field(field, available):
    if field in available:
        return field
    matches = [candidate for candidate in available if metric_key(field) == metric_key(candidate)]
    return matches[0] if len(matches) == 1 else field
