"""Analysis entry points with explicit statistical targets and auditable results."""

import warnings
from typing import List, Optional

import pandas as pd
from pydantic import BaseModel, Field

from . import significance_tests as st
from .validation import select_outcomes, validate_columns, validate_options


class AnalysisResults(BaseModel):
    significant_results: List[st.PosthocResult] = Field(default_factory=list)
    comparisons: List[st.PosthocResult] = Field(default_factory=list)
    info: Optional[str] = None
    a_priori_test: Optional[str] = None
    sample_size: Optional[int] = None
    input_sample_size: Optional[int] = None
    excluded_rows: int = 0
    dichotomous_flag: Optional[bool] = None
    levene_flag: Optional[bool] = None
    gaussian_flag: Optional[bool] = None
    omnibus_p_value: Optional[float] = None
    omnibus_significant: Optional[bool] = None
    test_name: Optional[str] = None
    status: str = "not_run"
    method: Optional[str] = None
    target: Optional[str] = None
    positive_event: Optional[str] = None
    alpha: float = 0.05
    notes: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)


def _start(df, alpha, minimum, method, outcome_type, n_resamples, random_state):
    validate_options(alpha, minimum, method, outcome_type, n_resamples, random_state)
    if alpha > 0.05:
        warnings.warn(
            "p_value_threshold exceeds the conventional 0.05 level.", UserWarning, stacklevel=3
        )
    if method == "auto":
        warnings.warn(
            "method='auto' uses legacy assumption-test routing and can change the statistical question. Prefer a prespecified method='mean' or 'rank'.",
            FutureWarning,
            stacklevel=3,
        )
    return AnalysisResults(
        input_sample_size=len(df),
        alpha=alpha,
        method=method,
        assumptions=[
            "Independent experimental units; correct randomization/pairing supplied by the caller.",
            "Fixed-horizon analysis. Multiplicity control covers pairs within this call only.",
        ],
        notes=["Normality and variance flags are diagnostics, not proof that assumptions hold."],
    )


def _clean(result, df, columns):
    clean = df.dropna(subset=columns).copy()
    result.sample_size = len(clean)
    result.excluded_rows = len(df) - len(clean)
    if result.excluded_rows:
        result.notes.append(
            f"Excluded {result.excluded_rows} rows with missing required values; missingness may bias estimates."
        )
    return clean


def _insufficient(result):
    result.status = "insufficient_data"
    result.info = "not enough data"
    return result


def _finish(result, p, name, posthoc):
    p = st.finite_pvalue(p)
    result.omnibus_p_value = p
    result.omnibus_significant = p < result.alpha
    result.test_name = name
    result.a_priori_test = f"{name}, p-value = {st.format_pvalue(p)}"
    result.comparisons = posthoc.comparisons
    result.significant_results = posthoc.significant_results if result.omnibus_significant else []
    if not result.omnibus_significant:
        result.status = "not_significant"
        result.info = f"not significant (p={st.format_pvalue(p)})"
    elif not result.significant_results:
        result.status = "omnibus_only"
        result.info = (
            "Overall difference detected; no pair identified after multiplicity adjustment."
        )
    else:
        result.status = "significant"
    return result


def _degenerate(result, error):
    result.status = "degenerate"
    result.info = f"Analysis unavailable: {error}"
    return result


def analyze_independent_groups(
    df: pd.DataFrame,
    variable_to_analyze: str,
    group_column: str,
    p_value_threshold: float = 0.05,
    min_sample_size: int = 25,
    *,
    method: str = "mean",
    outcome_type: str = "auto",
    positive_value=None,
    n_resamples: int = 9999,
    random_state: int = 0,
) -> AnalysisResults:
    """Analyze independent groups.

    Numeric ``method='mean'`` uses Welch ANOVA/Games-Howell; ``'anova'`` explicitly
    assumes equal variances; ``'rank'`` uses Kruskal-Wallis/Dunn-Holm. Legacy
    ``'auto'`` selects by diagnostics and warns. Binary outcomes use chi-square or
    exact/conditional Monte Carlo tests, with pair-specific exact fallback.

    ``outcome_type='auto'`` recognizes only boolean, 0/1 and conventional binary
    strings. Use ``positive_value`` for other binary encodings or
    ``outcome_type='numeric'`` to treat 0/1 as a numeric metric. Missing outcomes or
    group labels are excluded and counted. Invalid finite/range/shape inputs raise
    ValueError; insufficient/degenerate data have a distinct result status.
    """
    validate_columns(df, [variable_to_analyze, group_column])
    result = _start(
        df, p_value_threshold, min_sample_size, method, outcome_type, n_resamples, random_state
    )
    if method == "sign":
        raise ValueError("The sign test is only available for two paired conditions.")
    data = _clean(result, df, [variable_to_analyze, group_column])
    if data.empty:
        return _insufficient(result)
    if data[group_column].nunique() < 2:
        raise ValueError("At least two observed groups are required after removing missing rows.")
    data, binary, event = select_outcomes(data, [variable_to_analyze], outcome_type, positive_value)
    result.dichotomous_flag = binary
    result.positive_event = event
    result.target = (
        "positive-event probability"
        if binary
        else ("rank/distribution effect" if method == "rank" else "mean")
    )
    sizes = data.groupby(group_column, observed=True, sort=False).size()
    if (sizes < min_sample_size).any():
        return _insufficient(result)
    try:
        if binary:
            p, name = st.get_chi_square_test(
                data,
                group_column,
                variable_to_analyze,
                n_resamples=n_resamples,
                random_state=random_state,
            )
            pairs = st.get_chi_square_posthoc_results(
                data, group_column, variable_to_analyze, p_value_threshold
            )
        else:
            result.gaussian_flag = st.is_gaussian(data, variable_to_analyze, 0.05, group_column)
            result.levene_flag = st.is_levene_significant(
                data, group_column, variable_to_analyze, 0.05
            )
            selected = method
            if selected == "auto":
                selected = (
                    ("mean" if result.levene_flag else "anova") if result.gaussian_flag else "rank"
                )
                result.notes.append(
                    "Legacy routing used normality/variance diagnostics at fixed alpha=0.05."
                )
            result.target = "rank/distribution effect" if selected == "rank" else "mean"
            if selected == "rank":
                result.assumptions.append(
                    "Rank-distribution contrasts; interpretation as location differences requires comparable distribution shapes."
                )
                p = st.get_kruskal_wallis_significance(data, group_column, variable_to_analyze)
                name = "Kruskal-Wallis"
                pairs = st.get_dunn_posthoc_results(
                    data, group_column, variable_to_analyze, p_value_threshold
                )
                if (sizes < 5).any():
                    raise st.DegenerateDataError(
                        "Kruskal-Wallis approximation requires at least five observations per group."
                    )
            elif selected == "anova":
                result.assumptions.append(
                    "Equal variances and approximately normal residuals, or justified large-sample approximation."
                )
                p = st.get_oneway_anova_significance(data, group_column, variable_to_analyze)
                name = "One-way ANOVA"
                pairs = st.get_tukeyhsd_posthoc_results(
                    data, group_column, variable_to_analyze, p_value_threshold
                )
            else:
                result.assumptions.append(
                    "Finite variances and approximately normal sampling distributions of means; severe tails/outliers need separate assessment."
                )
                p = st.get_welch_anova_significance(data, group_column, variable_to_analyze)
                name = "Welch's ANOVA"
                pairs = st.get_games_howell_posthoc_results(
                    data, group_column, variable_to_analyze, p_value_threshold
                )
        if "Monte Carlo" in name:
            result.notes.append(
                f"Monte Carlo p-value: {n_resamples} draws, seed {random_state}; minimum resolution {1 / (n_resamples + 1):g}."
            )
        return _finish(result, p, name, pairs)
    except st.DegenerateDataError as error:
        return _degenerate(result, error)


def analyze_dependent_groups(
    df: pd.DataFrame,
    variables_to_compare: List[str],
    p_value_threshold: float = 0.05,
    min_sample_size: int = 25,
    *,
    method: str = "mean",
    outcome_type: str = "auto",
    positive_value=None,
    n_resamples: int = 9999,
    random_state: int = 0,
) -> AnalysisResults:
    """Analyze complete paired rows; the DataFrame index is never a subject ID.

    Numeric ``mean`` uses a paired t-test (two conditions) or repeated-measures
    ANOVA with sphericity correction and Bonferroni paired comparisons. ``rank``
    uses Wilcoxon (two) or Friedman with permutation comparisons. ``sign`` is an
    exact two-condition sign test that does not require symmetry of differences.
    Binary outcomes use McNemar or Cochran's Q. All conditions must share a binary
    encoding. Complete-case exclusions and required assumptions are returned.
    """
    validate_columns(df, variables_to_compare)
    if len(variables_to_compare) < 2:
        raise ValueError("At least two distinct conditions are required.")
    result = _start(
        df, p_value_threshold, min_sample_size, method, outcome_type, n_resamples, random_state
    )
    if method == "anova":
        raise ValueError(
            "method='anova' is for independent groups; use method='mean' for paired means."
        )
    if method == "sign" and len(variables_to_compare) != 2:
        raise ValueError("The sign test requires exactly two conditions.")
    data = _clean(result, df, variables_to_compare).reset_index(drop=True)
    result.assumptions.append(
        "Each row is one independent subject with correctly aligned repeated conditions; complete-case deletion is appropriate."
    )
    if data.empty:
        return _insufficient(result)
    data, binary, event = select_outcomes(data, variables_to_compare, outcome_type, positive_value)
    result.dichotomous_flag = binary
    result.positive_event = event
    result.target = "positive-event probability" if binary else "paired mean difference"
    if len(data) < min_sample_size:
        return _insufficient(result)
    try:
        if binary:
            if len(variables_to_compare) > 2:
                p, name = st.get_cochrans_q_test(
                    data, variables_to_compare, n_resamples=n_resamples, random_state=random_state
                )
            else:
                name = "McNemar"
            pair_p, pairs = st.get_mcnemar_results(
                data,
                variables_to_compare,
                p_value_threshold,
                n_resamples=n_resamples,
                random_state=random_state,
            )
            if len(variables_to_compare) == 2:
                p = pair_p
                name = pairs.comparisons[0].analysis_method
        else:
            result.gaussian_flag = st.are_differences_gaussian(data, variables_to_compare, 0.05)
            selected = ("mean" if result.gaussian_flag else "rank") if method == "auto" else method
            if selected == "mean":
                result.assumptions.append(
                    "Approximately normal paired differences/within-subject contrasts, or justified sampling approximation; sphericity corrected when violated."
                )
                p = st.get_repeated_measures_anova_significance(data, variables_to_compare)
                name = (
                    "Paired t-test" if len(variables_to_compare) == 2 else "Repeated measures ANOVA"
                )
                pairs = st.get_repeated_measures_anova_posthoc_results(
                    data, variables_to_compare, p_value_threshold
                )
            elif selected == "sign":
                result.target = "probability of a positive paired difference, conditional on a nonzero difference"
                result.notes.append("Sign test excludes zero differences.")
                p, pairs = st.get_sign_results(data, variables_to_compare, p_value_threshold)
                name = "Paired sign test"
            elif len(variables_to_compare) == 2:
                result.target = "symmetry of paired differences about zero"
                result.assumptions.append(
                    "Wilcoxon requires a justified signed-rank/symmetry hypothesis; nonnormality alone does not justify it."
                )
                p, pairs = st.get_wilcoxon_results(data, variables_to_compare, p_value_threshold)
                name = "Wilcoxon"
            else:
                result.target = "within-subject rank/distribution effect"
                result.assumptions.append(
                    "Condition labels are exchangeable within subjects under the permutation null."
                )
                p, name = st.get_friedman_test(
                    data, variables_to_compare, n_resamples=n_resamples, random_state=random_state
                )
                pairs = st.get_friedman_posthoc_results(
                    data,
                    variables_to_compare,
                    p_value_threshold,
                    n_resamples=n_resamples,
                    random_state=random_state,
                )
        if "permutation" in name or (
            not binary and result.target == "within-subject rank/distribution effect"
        ):
            result.notes.append(
                f"Within-subject permutations: {n_resamples} draws, seed {random_state}; minimum p-value resolution {1 / (n_resamples + 1):g}."
            )
        return _finish(result, p, name, pairs)
    except st.DegenerateDataError as error:
        return _degenerate(result, error)
