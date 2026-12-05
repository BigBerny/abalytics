"""Shared validation and binary encoding for public analysis functions."""

from numbers import Integral, Real

import numpy as np
import pandas as pd

_BINARY_PAIRS = (
    {"true": 1, "false": 0},
    {"yes": 1, "no": 0},
    {"y": 1, "n": 0},
    {"success": 1, "failure": 0},
)


def validate_alpha(alpha):
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, Real)
        or not np.isfinite(alpha)
        or not 0 < alpha < 1
    ):
        raise ValueError("p_value_threshold must be finite and strictly between 0 and 1.")


def validate_options(
    alpha, minimum=25, method="mean", outcome_type="auto", n_resamples=9999, random_state=0
):
    validate_alpha(alpha)
    if isinstance(minimum, bool) or not isinstance(minimum, Integral) or minimum < 2:
        raise ValueError("min_sample_size must be an integer of at least 2.")
    if not isinstance(method, str) or method not in {"mean", "rank", "auto", "anova", "sign"}:
        raise ValueError("method must be mean, rank, auto, anova, or sign.")
    if not isinstance(outcome_type, str) or outcome_type not in {"auto", "numeric", "binary"}:
        raise ValueError("outcome_type must be auto, numeric, or binary.")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, Integral) or n_resamples < 99:
        raise ValueError("n_resamples must be an integer of at least 99.")
    if isinstance(random_state, bool) or not isinstance(random_state, Integral) or random_state < 0:
        raise ValueError("random_state must be a nonnegative integer.")


def validate_columns(df, columns):
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame.")
    if not df.columns.is_unique:
        raise ValueError("DataFrame column names must be unique.")
    if (
        not isinstance(columns, (list, tuple, pd.Index))
        or len(columns) == 0
        or len(set(columns)) != len(columns)
    ):
        raise ValueError("Select distinct columns.")
    missing = [str(c) for c in columns if c not in df]
    if missing:
        raise ValueError("Columns not found in DataFrame: " + ", ".join(missing))


def numeric_frame(df):
    if any(
        not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_complex_dtype(df[c]) for c in df
    ):
        raise ValueError(
            "Outcomes must be real numeric values or explicitly encoded binary values."
        )
    result = df.astype(float)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Outcomes must contain only finite values after missing rows are removed.")
    return result


def binary_mapping(values, positive_value=None):
    """Recognize only unambiguous encodings; never infer success from frequency."""
    values = list(pd.unique(pd.Series(values).dropna()))
    if not values:
        return None
    if positive_value is not None:
        if len(values) > 2 or (len(values) == 2 and positive_value not in values):
            raise ValueError(
                "Binary outcomes need at most two shared values including positive_value."
            )
        return {v: int(v == positive_value) for v in values}
    if all(isinstance(v, (Real, np.bool_, bool)) and v in (0, 1) for v in values):
        return {v: int(v) for v in values}
    if all(isinstance(v, str) for v in values):
        normalized = {v: v.strip().lower() for v in values}
        for pair in _BINARY_PAIRS:
            if set(normalized.values()).issubset(pair):
                return {v: pair[n] for v, n in normalized.items()}
    return None


def normalize_binary(df, columns, positive_value=None):
    validate_columns(df, columns)
    values = df[columns].to_numpy().ravel()
    if any(isinstance(v, Real) and not np.isfinite(v) for v in values):
        raise ValueError("Binary numeric values must be finite.")
    mapping = binary_mapping(values, positive_value)
    if mapping is None:
        raise ValueError(
            "Ambiguous binary encoding. Supply positive_value (and use a shared encoding across conditions)."
        )
    result = df.copy()
    for column in columns:
        if result[column].isna().any():
            raise ValueError("Remove missing binary observations before testing.")
        result[column] = result[column].map(mapping).astype(int)
    event = (
        str(positive_value)
        if positive_value is not None
        else ", ".join(str(v) for v, n in mapping.items() if n == 1)
    )
    return result, event or "1 / True (unobserved)"


def select_outcomes(df, columns, outcome_type, positive_value):
    if outcome_type == "numeric" and positive_value is not None:
        raise ValueError("positive_value is only valid for binary outcomes.")
    mapping = binary_mapping(df[columns].to_numpy().ravel(), positive_value)
    binary = (
        outcome_type == "binary"
        or positive_value is not None
        or (outcome_type == "auto" and mapping is not None)
    )
    if binary:
        result, event = normalize_binary(df, columns, positive_value)
        return result, True, event
    result = df.copy()
    result[columns] = numeric_frame(df[columns])
    return result, False, None
