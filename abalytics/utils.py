"""Presentation and reshaping utilities; neither silently changes caller data."""

from typing import List, Optional

import pandas as pd
from tabulate import tabulate

from .analysis import AnalysisResults
from .significance_tests import format_pvalue
from .validation import validate_columns


def get_table_header(max_identifier_length: int) -> str:
    if max_identifier_length > 0:
        return f"{'Identifier':<{max_identifier_length}}{'n':>10}    {'Result'}"
    return f"{'n':>10}    {'Result'}"


def format_results_as_table(
    abalytics_results: List[AnalysisResults],
    identifiers_list: Optional[List[dict]] = None,
    show_only_significant_results: bool = False,
    show_details: bool = False,
    output_format: str = "simple",
) -> str:
    """Render all comparisons by default, or only omnibus-gated significant pairs.

    p-values are multiplicity-adjusted. Details include analysis status, positive
    event, excluded rows and effect intervals where estimated. Input identifiers
    are copied; they are never mutated. Supports tabulate's table formats.
    """
    if identifiers_list is not None and len(identifiers_list) != len(abalytics_results):
        raise ValueError("The number of identifiers must match the number of results.")
    identifiers_list = (
        identifiers_list if identifiers_list is not None else [{} for _ in abalytics_results]
    )
    rows = []
    for analysis, identifier in zip(abalytics_results, identifiers_list):
        pairs = (
            analysis.significant_results
            if show_only_significant_results
            else (analysis.comparisons or analysis.significant_results)
        )
        if show_only_significant_results and not pairs:
            continue
        for pair in pairs or [None]:
            row = dict(identifier)
            row.update(
                {
                    "n": analysis.sample_size,
                    "Result": pair.result_pretty_text if pair else None,
                    "p-value": format_pvalue(pair.p_value) if pair else None,
                }
            )
            if analysis.info:
                row["info"] = analysis.info
            if show_details:
                row.update(
                    {
                        "Analysis method": pair.analysis_method if pair else analysis.test_name,
                        "Status": analysis.status,
                        "Gaussian": analysis.gaussian_flag,
                        "Levene": analysis.levene_flag,
                        "A priori test": analysis.a_priori_test,
                        "Excluded rows": analysis.excluded_rows,
                        "Positive event": analysis.positive_event,
                    }
                )
                if pair:
                    row.update(
                        {
                            "Correction": pair.correction_method,
                            "Effect": pair.effect_name,
                            "Estimate": pair.effect_size,
                            "CI": str(pair.confidence_interval)
                            if pair.confidence_interval
                            else None,
                            "CI method": pair.ci_method,
                        }
                    )
            rows.append(row)
    return tabulate(
        rows, headers="keys", floatfmt=".3f", tablefmt=output_format, disable_numparse=True
    )


def convert_long_to_wide(
    df: pd.DataFrame,
    index_col: str,
    columns_col: str,
    flatten_columns: bool = True,
    *,
    aggregation=None,
) -> pd.DataFrame:
    """Pivot subject/condition rows, rejecting duplicates unless aggregation is explicit.

    ``aggregation`` can be a pandas aggregation name or callable (e.g. ``'mean'``).
    Missing subject/condition keys and flattened-name collisions are rejected.
    Missing outcome values are preserved for subsequent complete-case analysis.
    """
    validate_columns(df, [index_col, columns_col])
    if df[[index_col, columns_col]].isna().any().any():
        raise ValueError("Subject and condition keys must not be missing.")
    values = [c for c in df if c not in [index_col, columns_col]]
    if not values:
        raise ValueError("At least one outcome column is required.")
    data = df
    if df.duplicated([index_col, columns_col]).any() and aggregation is None:
        raise ValueError("Duplicate subject/condition rows; choose aggregation explicitly.")
    if aggregation is not None:
        data = df.groupby([index_col, columns_col], observed=True, sort=False, as_index=False)[
            values
        ].agg(aggregation)
    wide = data.pivot(index=index_col, columns=columns_col, values=values)
    if flatten_columns:
        names = [f"{a}_{b}" for a, b in wide.columns]
        if len(set(names)) != len(names) or index_col in names:
            raise ValueError(
                "Flattened column names collide; use flatten_columns=False or rename inputs."
            )
        wide.columns = names
    return wide.reset_index()
