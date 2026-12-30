"""Holdout linear/logistic modeling; preprocessing is fitted on training rows."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _execute_encoded(df: pd.DataFrame, target: str | None = None, features: list | None = None,
            task: str = "regression", test_size: float = 0.2, round_to: int | None = None,
            random_state: int = 42, encoding: str = "onehot", model: str | None = None,
            classification_threshold: float = 0.5, missing_policy: str = "error") -> dict:
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
    from sklearn.impute import SimpleImputer

    if task not in {"regression", "classification"}:
        raise ValueError("task must be regression or classification")
    if not target or target not in df.columns:
        raise KeyError(f"Target column not found: {target}")
    columns = list(features) if features is not None else [c for c in df.columns if c != target]
    if not columns or len(columns) != len(set(columns)) or target in columns:
        raise ValueError("features must be nonempty, unique, and exclude target")
    missing = set(columns) - set(df.columns)
    if missing:
        raise KeyError(f"Columns not found: {sorted(missing)}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must lie strictly between 0 and 1")
    data = df[columns + [target]].copy()
    if missing_policy == "drop":
        data = data.dropna()
    elif data[target].isna().any():
        raise ValueError("Missing target values require an explicit drop policy or upstream handling")
    if len(data) < 5:
        raise ValueError("Not enough complete observations")
    categoricals = [c for c in columns if not pd.api.types.is_numeric_dtype(data[c])]
    if encoding not in {"onehot", "ordinal", "none"}:
        raise ValueError("encoding must be onehot, ordinal, or none")
    if categoricals and encoding == "none":
        raise ValueError("Categorical features require explicit encoding")
    estimator_name = model or ("logistic" if task == "classification" else "linear")
    if estimator_name not in {"linear", "logistic"} or (task == "regression" and estimator_name != "linear"):
        raise ValueError("Unsupported task/model combination")
    Xtr, Xte, ytr, yte = train_test_split(data[columns], data[target], test_size=test_size, random_state=random_state)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False) if encoding == "onehot" else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if missing_policy == "impute":
        numeric = [c for c in columns if c not in categoricals]
        categorical_pipeline = make_pipeline(SimpleImputer(strategy="most_frequent"), encoder)
        transform = ColumnTransformer([("categorical", categorical_pipeline, categoricals),
                                       ("numeric", SimpleImputer(strategy="median"), numeric)])
    else:
        transform = ColumnTransformer([("categorical", encoder, categoricals)], remainder="passthrough")
    estimator = LogisticRegression(max_iter=1000, random_state=random_state) if estimator_name == "logistic" else LinearRegression()
    pipeline = make_pipeline(transform, estimator).fit(Xtr, ytr)
    predictions = pipeline.predict(Xte)
    out = {"task": task, "model": estimator_name, "train_rows": len(Xtr), "test_rows": len(Xte)}
    if task == "classification":
        if estimator_name == "linear":
            if not set(data[target].unique()) <= {0, 1}:
                raise ValueError("Linear classification threshold requires binary 0/1 targets")
            predictions = (predictions >= classification_threshold).astype(int)
        out["prediction_accuracy"] = float(accuracy_score(yte, predictions))
    else:
        mse = float(mean_squared_error(yte, predictions))
        out.update(mse=mse, rmse=float(np.sqrt(mse)), mae=float(mean_absolute_error(yte, predictions)),
                   r2_score=float(r2_score(yte, predictions)), intercept=float(estimator.intercept_))
    if any(isinstance(v, float) and not np.isfinite(v) for v in out.values()):
        raise ValueError("Model produced non-finite metrics")
    if round_to is not None:
        import warnings
        warnings.warn("round_to is deprecated and ignored; use terminal format_output_values", DeprecationWarning, stacklevel=2)
    return {"out_1": pd.DataFrame([out])}


from typing import Any, Dict, List, Optional

import pandas as pd


def _execute_legacy(
    df: pd.DataFrame,
    target: Optional[str] = None,
    features: Optional[List[str]] = None,
    task: str = "regression",
    test_size: float = 0.2,
    round_to: Optional[int] = None,
    random_state: int = 42,
    one_hot_columns: Optional[List[str]] = None,
    model: str = "auto",
    evaluation_metric: str = "all",
    prediction_threshold: float = 0.5,
    split_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Fit a simple linear/logistic model and report fit quality.

    task='regression' -> linear regression, returns r2 / coefficients.
    task='classification' -> logistic regression, returns prediction_accuracy.
    Kept intentionally lightweight (no tuning) to stay within 'data analysis'
    rather than deep data-science modeling.
    """
    if df is None:
        raise ValueError("simple_regression requires an input DataFrame")
    if round_to is not None:
        import warnings
        warnings.warn("round_to is deprecated and ignored; use terminal format_output_values", DeprecationWarning, stacklevel=2)
    if not target:
        raise ValueError("simple_regression requires a `target` column")
    if not df.columns.is_unique:
        raise ValueError("simple_regression requires unique column labels")
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import accuracy_score, r2_score, mean_squared_error
    from sklearn.model_selection import train_test_split

    cols = list(features or [c for c in df.columns if c not in {target, split_col}])
    # Expand already materialized one-hot features without re-label-encoding originals.
    expanded = []
    for column in cols:
        dummy_columns = [c for c in df.columns if c.startswith(column + "_")]
        if dummy_columns and (column not in df or not pd.api.types.is_numeric_dtype(df[column])):
            expanded.extend(dummy_columns)
        else:
            expanded.append(column)
    cols = list(dict.fromkeys(expanded))
    use = [c for c in cols + [target] if c in df.columns]
    missing = [c for c in cols + [target] if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")

    if one_hot_columns:
        expected = pd.get_dummies(df[one_hot_columns], dtype=int)
        overlap = set(expected.columns) & set(df.columns)
        if overlap and (overlap != set(expected.columns) or any(
                not df[name].eq(expected[name]).all() for name in expected.columns)):
            raise ValueError("Existing one-hot columns conflict with categorical sources")
        if not overlap:
            df = df.join(expected)
        cols = list(dict.fromkeys([c for c in cols if c not in one_hot_columns] + list(expected.columns)))
        use = list(dict.fromkeys(cols + [target]))
    # Encode each column: numeric coercion first, else label-encode categoricals
    enc = {}
    for c in use:
        num = pd.to_numeric(df[c], errors="coerce")
        if num.notna().mean() >= 0.5:
            enc[c] = num
        else:
            enc[c] = pd.Series(pd.factorize(df[c].astype(str))[0], index=df.index).replace(-1, pd.NA)
    data = pd.DataFrame(enc).dropna()
    if data.empty or len(data) < 5:
        raise ValueError("simple_regression: not enough usable rows after encoding")
    X, y = data[[c for c in use if c != target]], data[target]

    if split_col:
        membership = df.loc[data.index, split_col]
        if not pd.api.types.is_bool_dtype(membership):
            raise TypeError("split_col must contain boolean training membership")
        Xtr, Xte, ytr, yte = X.loc[membership], X.loc[~membership], y.loc[membership], y.loc[~membership]
    else:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=random_state)
    if model not in {"auto", "linear", "logistic"}:
        raise ValueError("model must be auto/linear/logistic")
    if model == "logistic" or (model == "auto" and task == "classification"):
        model = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
        acc = accuracy_score(yte, model.predict(Xte))
        out = {"task": "classification", "prediction_accuracy": float(acc)}
    else:
        model = LinearRegression().fit(Xtr, ytr)
        predictions = model.predict(Xte)
        r2 = r2_score(yte, predictions)
        mse = float(mean_squared_error(yte, predictions))
        out = {"task": "regression", "r2_score": float(r2),
               "intercept": float(model.intercept_),
               "mse": mse, "mean_squared_error": mse,
               "rmse": mse ** 0.5, "root_mean_squared_error": mse ** 0.5}
        if evaluation_metric == "accuracy" or task == "classification":
            if not set(y.dropna()).issubset({0, 1}):
                raise ValueError("Thresholded linear-model accuracy requires a binary 0/1 target")
            out["prediction_accuracy"] = float(accuracy_score(yte, predictions >= prediction_threshold))
            out["prediction_threshold"] = prediction_threshold
    out.update(random_state=random_state, train_rows=len(Xtr), test_rows=len(Xte))
    return {"out_1": pd.DataFrame([out])}


def execute(df, target=None, features=None, task="regression", test_size=0.2,
            round_to=None, random_state=42, one_hot_columns=None, model="auto",
            evaluation_metric="all", prediction_threshold=0.5, split_col=None,
            encoding=None, classification_threshold=None, missing_policy="error"):
    """Preserve legacy split controls and the upstream explicit encoding API."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("simple_regression requires a pandas DataFrame")
    if missing_policy not in {"error", "drop", "impute"}:
        raise ValueError("missing_policy must be error, drop, or impute")
    selected = list(features) if features is not None else [c for c in df.columns if c not in {target, split_col}]
    inspected = [c for c in selected + ([target] if target else []) if c in df.columns]
    missing_counts = df[inspected].isna().sum()
    from flowagent.utils.audit import audit
    audit("regression_missing_policy", policy=missing_policy, input_rows=len(df),
          missing_counts={str(k): int(v) for k, v in missing_counts.items() if v},
          rows_to_drop=int(df[inspected].isna().any(axis=1).sum()) if missing_policy == "drop" else 0)
    if missing_policy == "error" and missing_counts.any():
        raise ValueError(f"Missing values in model inputs; choose an explicit policy or preprocess upstream: {missing_counts[missing_counts > 0].to_dict()}")
    if missing_policy == "impute" and (encoding is None or one_hot_columns or split_col):
        raise ValueError("missing_policy=impute requires explicit encoding and no legacy split controls")
    if missing_policy == "drop":
        df = df.dropna(subset=inspected)
    if encoding is not None or classification_threshold is not None:
        if one_hot_columns or split_col:
            raise ValueError("Explicit encoding cannot be combined with legacy one_hot_columns/split_col")
        return _execute_encoded(df, target=target, features=features, task=task,
            test_size=test_size, round_to=round_to, random_state=random_state,
            encoding=encoding or "onehot", model=None if model == "auto" else model,
            classification_threshold=prediction_threshold if classification_threshold is None else classification_threshold,
            missing_policy=missing_policy)
    return _execute_legacy(df, target=target, features=features, task=task,
        test_size=test_size, round_to=round_to, random_state=random_state,
        one_hot_columns=one_hot_columns, model=model or "auto", evaluation_metric=evaluation_metric,
        prediction_threshold=prediction_threshold, split_col=split_col)
