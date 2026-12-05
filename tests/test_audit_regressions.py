"""Regression and numerical-reference checks from the 4.0.1 audit."""

import numpy as np
import pandas as pd
import pingouin as pg
import pytest
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar

from abalytics import analyze_dependent_groups as dep
from abalytics import analyze_independent_groups as ind
from abalytics import significance_tests as st
from abalytics.analysis import AnalysisResults
from abalytics.utils import convert_long_to_wide, format_results_as_table


@pytest.fixture
def normal():
    rng = np.random.default_rng(12)
    return pd.DataFrame(
        {"x": np.r_[rng.normal(0, 1, 100), rng.normal(4, 1, 100)], "g": ["A"] * 100 + ["B"] * 100}
    )


@pytest.fixture
def paired():
    rng = np.random.default_rng(12)
    return pd.DataFrame({"a": rng.normal(0, 1, 100), "b": rng.normal(4, 1, 100)})


@pytest.fixture
def binary():
    return pd.DataFrame({"a": [0] * 80 + [1] * 20, "b": [0] * 20 + [1] * 80})


def test_two_group_anova_equals_squared_t(normal):
    expected = stats.ttest_ind(normal.x[:100], normal.x[100:], equal_var=True).pvalue
    assert st.get_oneway_anova_significance(normal, "g", "x") == pytest.approx(
        expected, rel=1e-10, abs=0
    )


def test_two_group_welch_equals_welch_t(normal):
    normal.loc[100:, "x"] *= 3
    expected = stats.ttest_ind(normal.x[:100], normal.x[100:], equal_var=False).pvalue
    assert st.get_welch_anova_significance(normal, "g", "x") == pytest.approx(
        expected, rel=1e-10, abs=0
    )


def test_two_condition_rm_equals_paired_t(paired):
    expected = stats.ttest_rel(paired.a, paired.b).pvalue
    assert st.get_repeated_measures_anova_significance(paired, ["a", "b"]) == pytest.approx(
        expected, rel=1e-10, abs=0
    )


def test_sphericity_correction_matches_reference():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {"a": rng.normal(0, 1, 100), "b": rng.normal(0.7, 1, 100), "c": rng.normal(1.2, 7, 100)}
    )
    ref = pg.rm_anova(df, correction=True)
    assert not ref.sphericity.iloc[0]
    assert st.get_repeated_measures_anova_significance(df, list(df)) == pytest.approx(
        ref["p_GG_corr" if "p_GG_corr" in ref else "p-GG-corr"].iloc[0]
    )


def test_binary_exact_fallback_reference():
    df = pd.DataFrame({"x": [0] * 25 + [1] * 6 + [0] * 19, "g": ["A"] * 25 + ["B"] * 25})
    assert st.get_chi_square_significance(df, "g", "x") == pytest.approx(
        stats.fisher_exact([[0, 25], [6, 19]]).pvalue
    )


def test_mcnemar_reference(binary):
    p, _ = st.get_mcnemar_results(binary, ["a", "b"], 0.05)
    assert p == pytest.approx(mcnemar(pd.crosstab(binary.a, binary.b), exact=False).pvalue)


def test_wilcoxon_reference(paired):
    p, _ = st.get_wilcoxon_results(paired, ["a", "b"], 0.05)
    assert p == pytest.approx(stats.wilcoxon(paired.a, paired.b).pvalue)


def test_friedman_reference():
    rng = np.random.default_rng(19)
    df = pd.DataFrame(rng.exponential(size=(40, 3)), columns=["a", "b", "c"])
    assert st.get_friedman_significance(df, list(df), permutation=False) == pytest.approx(
        stats.friedmanchisquare(df.a, df.b, df.c).pvalue
    )


def test_named_index_preserves_result(paired):
    assert dep(paired.rename_axis("participant"), ["a", "b"]) == dep(paired, ["a", "b"])


def test_duplicate_index_preserves_row_pairing(paired):
    expected = st.get_repeated_measures_anova_significance(paired, ["a", "b"])
    paired.index = np.repeat(np.arange(50), 2)
    assert st.get_repeated_measures_anova_significance(paired, ["a", "b"]) == pytest.approx(
        expected, rel=1e-10, abs=0
    )


def test_value_column_supported(paired):
    assert dep(paired.rename(columns={"a": "value"}), ["value", "b"]).significant_results


def test_integer_group_labels_supported(normal):
    assert ind(normal.assign(g=[1] * 100 + [2] * 100), "x", "g").significant_results


def test_missing_group_dropped_or_explicitly_rejected(normal):
    dirty = pd.concat([normal, pd.DataFrame({"x": [3.0], "g": [None]})], ignore_index=True)
    try:
        actual = ind(dirty, "x", "g")
    except ValueError:
        return
    expected = ind(normal, "x", "g")
    assert actual.significant_results == expected.significant_results
    assert actual.sample_size == expected.sample_size
    assert actual.excluded_rows == 1


def test_binary_strings_supported_or_explicitly_rejected(binary):
    try:
        result = dep(binary.replace({0: "no", 1: "yes"}), ["a", "b"])
    except ValueError:
        return
    assert result.significant_results


def test_binary_float_encoding_not_silently_truncated(binary):
    df = binary.assign(c=binary.a).replace({0: 0.1, 1: 0.9})
    try:
        result = dep(df, list(df), outcome_type="binary", positive_value=0.9)
    except ValueError:
        return
    assert result.significant_results


def test_constant_boolean_conditions_do_not_use_numeric_subtraction():
    df = pd.DataFrame({"a": [False] * 100, "b": [True] * 100})
    assert dep(df, ["a", "b"]).significant_results


@pytest.mark.parametrize("alpha", [np.nan, -0.01, 0, 1.1])
def test_invalid_alpha_rejected(normal, alpha):
    with pytest.raises(ValueError):
        ind(normal, "x", "g", p_value_threshold=alpha)


def test_infinity_rejected(normal):
    normal.loc[0, "x"] = np.inf
    with pytest.raises(ValueError):
        ind(normal, "x", "g")


def test_empty_conditions_rejected(paired):
    with pytest.raises(ValueError):
        dep(paired, [])


def test_identical_paired_values_return_finite_no_difference():
    df = pd.DataFrame({"a": np.arange(100.0), "b": np.arange(100.0)})
    result = dep(df, ["a", "b"])
    assert not result.significant_results
    assert "nan" not in (result.info or "")


def test_constant_numeric_not_reported_as_nan():
    result = ind(pd.DataFrame({"x": [0.0] * 100, "g": ["A"] * 50 + ["B"] * 50}), "x", "g")
    assert "nan" not in (result.info or "")


def test_posthoc_uses_exact_test_for_sparse_pairs():
    df = pd.DataFrame(
        {
            "x": [0] * 25 + [1] * 6 + [0] * 19 + [1] * 20 + [0] * 5,
            "g": ["A"] * 25 + ["B"] * 25 + ["C"] * 25,
        }
    )
    result = ind(df, "x", "g")
    assert stats.fisher_exact([[0, 25], [6, 19]]).pvalue * 3 > 0.05
    assert not any(
        {g.name for g in pair.groups} == {"A", "B"} for pair in result.significant_results
    )


def test_binary_posthoc_returns_adjusted_pvalue():
    df = pd.DataFrame(
        {
            "x": [1] * 40 + [0] * 60 + [1] * 20 + [0] * 80 + [1] * 10 + [0] * 90,
            "g": ["A"] * 100 + ["B"] * 100 + ["C"] * 100,
        }
    )
    result = ind(df, "x", "g")
    pair = next(p for p in result.significant_results if {g.name for g in p.groups} == {"A", "B"})
    assert pair.p_value == pytest.approx(stats.chi2_contingency([[60, 40], [80, 20]]).pvalue * 3)


def test_significant_omnibus_is_not_reported_nonsignificant():
    x = stats.norm.ppf((np.arange(30) + 0.5) / 30)
    df = pd.DataFrame({"x": np.r_[x, x, x + 0.56], "g": ["A"] * 30 + ["B"] * 30 + ["C"] * 30})
    assert st.get_oneway_anova_significance(df, "g", "x") < 0.05
    result = ind(df, "x", "g", method="anova")
    assert result.status == "omnibus_only"
    assert not (result.info or "").startswith("not significant")


def test_equal_medians_not_reported_as_strictly_ordered():
    a = np.r_[np.repeat(-10.0, 49), [0.0, 0.0], np.repeat(1.0, 49)]
    b = np.r_[np.repeat(-1.0, 49), [0.0, 0.0], np.repeat(10.0, 49)]
    result = ind(
        pd.DataFrame({"x": np.r_[a, b], "g": ["A"] * 100 + ["B"] * 100}), "x", "g", method="rank"
    )
    assert result.significant_results
    assert all(" > " not in p.result_pretty_text for p in result.significant_results)


def test_duplicate_subject_condition_requires_explicit_aggregation():
    df = pd.DataFrame(
        {
            "id": [1, 1, 1, 2, 2],
            "condition": ["A", "A", "B", "A", "B"],
            "value": [10, 999, 20, 30, 40],
        }
    )
    with pytest.raises(ValueError):
        convert_long_to_wide(df, "id", "condition")


def test_formatter_preserves_identifiers():
    ids = [{"test": "foo"}]
    format_results_as_table([AnalysisResults(info="not enough data", sample_size=2)], ids)
    assert ids == [{"test": "foo"}]
