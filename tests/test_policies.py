"""Numerical oracles, statistical policies, invariance, and complete result records."""

from itertools import permutations, product

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.contingency_tables import cochrans_q

from abalytics import analyze_dependent_groups as dep
from abalytics import analyze_independent_groups as ind
from abalytics import significance_tests as st
from abalytics.utils import convert_long_to_wide, format_results_as_table


def independent():
    rng = np.random.default_rng(31)
    return pd.DataFrame(
        {
            "x": np.r_[rng.normal(0, 1, 40), rng.normal(0.1, 2, 40), rng.normal(2, 1, 40)],
            "g": ["A"] * 40 + ["B"] * 40 + ["C"] * 40,
        }
    )


def test_mean_target_does_not_change_with_normality():
    df = independent()
    df.x = np.exp(df.x)
    result = ind(df, "x", "g")
    assert result.gaussian_flag is False
    assert result.test_name == "Welch's ANOVA"
    assert result.target == "mean"
    assert len(result.comparisons) == 3


def test_legacy_auto_is_explicit_and_warns(independent_normal_equal_var, independent_nonnormal):
    with pytest.warns(FutureWarning, match="legacy"):
        a = ind(independent_normal_equal_var, "value", "group", method="auto")
    with pytest.warns(FutureWarning, match="legacy"):
        b = ind(independent_nonnormal, "value", "group", method="auto")
    assert a.test_name == "One-way ANOVA"
    assert b.test_name == "Kruskal-Wallis"


@pytest.mark.parametrize("alpha", [0.01, 0.05])
def test_pair_records_are_complete_and_consistent(alpha):
    result = ind(independent(), "x", "g", p_value_threshold=alpha)
    assert len(result.comparisons) == 3
    for pair in result.comparisons:
        assert pair.p_value == pair.adjusted_p_value
        assert pair.significant == (pair.p_value < alpha)
        assert pair.family_size == 3
        assert pair.effect_size == pytest.approx(pair.groups[0].mean - pair.groups[1].mean)
        lo, hi = pair.confidence_interval
        assert lo <= pair.effect_size <= hi
        assert pair.confidence_level == 1 - alpha
        assert pair.ci_scope == "familywise"
    assert result.significant_results == [p for p in result.comparisons if p.significant]


def test_paired_t_interval_matches_scipy():
    rng = np.random.default_rng(12)
    df = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(0.3, size=60)})
    actual = dep(df, list(df)).comparisons[0]
    ref = stats.ttest_rel(df.a, df.b)
    assert actual.p_value == pytest.approx(ref.pvalue)
    assert actual.confidence_interval == pytest.approx(tuple(ref.confidence_interval()))


def test_games_howell_two_groups_matches_welch_interval():
    df = independent().query("g != 'C'")
    pair = ind(df, "x", "g").comparisons[0]
    a = df.loc[df.g == "A", "x"]
    b = df.loc[df.g == "B", "x"]
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert pair.p_value == pytest.approx(ref.pvalue)
    assert pair.confidence_interval == pytest.approx(tuple(ref.confidence_interval()))


def test_tukey_interval_orientation():
    df = independent()
    result = ind(df, "x", "g", method="anova")
    for pair in result.comparisons:
        delta = pair.groups[0].mean - pair.groups[1].mean
        lo, hi = pair.confidence_interval
        assert (lo + hi) / 2 == pytest.approx(delta)
        assert (lo > 0 or hi < 0) == pair.significant


def test_binary_success_encoding_and_units():
    df = pd.DataFrame(
        {
            "x": ["failure"] * 90 + ["success"] * 10 + ["failure"] * 60 + ["success"] * 40,
            "g": ["A"] * 100 + ["B"] * 100,
        }
    )
    result = ind(df, "x", "g")
    pair = result.comparisons[0]
    assert result.positive_event == "success"
    assert [g.mean for g in pair.groups] == [0.1, 0.4]
    assert pair.effect_size == pytest.approx(-0.3)
    assert "positive-event" in pair.result_pretty_text
    assert pair.confidence_interval[0] <= -0.3 <= pair.confidence_interval[1]


def test_unknown_binary_encoding_requires_explicit_event():
    df = pd.DataFrame({"x": ["lost"] * 30 + ["won"] * 70, "g": ["A"] * 50 + ["B"] * 50})
    with pytest.raises(ValueError, match="numeric|encoding"):
        ind(df, "x", "g")
    result = ind(df, "x", "g", positive_value="won")
    assert result.positive_event == "won"
    assert result.dichotomous_flag


def test_two_distinct_numeric_values_are_not_automatically_binary():
    df = pd.DataFrame({"x": [10, 20] * 30 + [10] * 30 + [20] * 30, "g": ["A"] * 60 + ["B"] * 60})
    assert not ind(df, "x", "g").dichotomous_flag
    assert ind(df, "x", "g", outcome_type="binary", positive_value=20).dichotomous_flag


def test_numeric_override_for_zero_one():
    df = pd.DataFrame({"x": [0, 1] * 30 + [0] * 30 + [1] * 30, "g": ["A"] * 60 + ["B"] * 60})
    assert ind(df, "x", "g", outcome_type="numeric").test_name == "Welch's ANOVA"


def test_constant_binary_retains_full_contingency_table():
    result = dep(pd.DataFrame({"a": [0] * 40, "b": [1] * 40}), ["a", "b"])
    assert result.status == "significant"
    assert result.comparisons[0].effect_size == -1
    same = dep(pd.DataFrame({"a": [False] * 40, "b": [False] * 40}), ["a", "b"])
    assert same.omnibus_p_value == 1
    assert same.status == "not_significant"


def test_mcnemar_multiple_returns_cochran_global_and_adjusted_pairs():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({str(i): rng.binomial(1, p, 100) for i, p in enumerate([0.2, 0.5, 0.8])})
    p, result = st.get_mcnemar_results(df, list(df), 0.05)
    assert p == pytest.approx(cochrans_q(df.to_numpy()).pvalue)
    assert len(result.comparisons) == 3
    assert all(r.p_value == min(1, 3 * r.raw_p_value) for r in result.comparisons)


def test_sparse_multigroup_conditional_mc_matches_exhaustive_tables():
    counts = [0, 2, 4]
    sizes = [5, 5, 5]
    total = sum(counts)
    observed = np.column_stack([np.array(sizes) - counts, counts])
    expected = stats.contingency.expected_freq(observed)

    def statistic(table):
        return np.sum((table - expected) ** 2 / expected)

    threshold = statistic(observed)
    exact = 0
    for c in product(range(6), repeat=3):
        if sum(c) != total:
            continue
        table = np.column_stack([np.array(sizes) - c, c])
        if statistic(table) >= threshold - 1e-12:
            exact += stats.multivariate_hypergeom.pmf(c, sizes, total)
    df = pd.DataFrame(
        {
            "g": np.repeat(["A", "B", "C"], 5),
            "x": np.concatenate([np.r_[np.ones(c), np.zeros(5 - c)] for c in counts]),
        }
    )
    p, name = st.get_chi_square_test(df, "g", "x", n_resamples=19999, random_state=42)
    assert "Monte Carlo" in name
    assert p == pytest.approx(exact, abs=0.015)
    assert st.get_chi_square_test(df, "g", "x", n_resamples=19999, random_state=42)[0] == p


def test_friedman_permutation_matches_exhaustive_row_permutations_with_ties():
    df = pd.DataFrame([[1, 1, 3], [1, 2, 3], [2, 1, 3]], columns=["a", "b", "c"])
    ranks = stats.rankdata(df.to_numpy(), axis=1)
    observed = np.sum(ranks.sum(axis=0) ** 2)
    values = []
    for rows in product(*[list(permutations(row)) for row in ranks]):
        values.append(np.sum(np.asarray(rows).sum(axis=0) ** 2))
    exact = np.mean(np.asarray(values) >= observed - 1e-12)
    p, name = st.get_friedman_test(df, list(df), n_resamples=19999, random_state=4)
    assert "permutation" in name
    assert p == pytest.approx(exact, abs=0.015)


def test_cochran_sparse_permutation_matches_exhaustive():
    df = pd.DataFrame([[1, 0, 0], [1, 0, 0], [1, 1, 0]], columns=["a", "b", "c"])

    def statistic(rows):
        sums = np.asarray(rows).sum(axis=0)
        return np.sum((sums - sums.mean()) ** 2)

    observed = statistic(df)
    vals = [
        statistic(rows) for rows in product(*[list(permutations(row)) for row in df.to_numpy()])
    ]
    exact = np.mean(np.asarray(vals) >= observed - 1e-12)
    p, name = st.get_cochrans_q_test(df, list(df), n_resamples=19999, random_state=14)
    assert "permutation" in name
    assert p == pytest.approx(exact, abs=0.015)


def test_paired_rank_permutation_against_exact_swaps():
    df = pd.DataFrame([[1, 2, 3], [1, 3, 2], [2, 1, 3], [1, 2, 3]], columns=["a", "b", "c"])
    ranks = stats.rankdata(df.to_numpy(), axis=1)
    result = st.get_friedman_posthoc_results(df, list(df), 0.05, n_resamples=19999, random_state=0)
    for pair, (i, j) in zip(result.comparisons, [(0, 1), (0, 2), (1, 2)]):
        d = ranks[:, i] - ranks[:, j]
        exact = np.mean(
            [
                abs(np.mean(d * np.array(signs))) >= abs(d.mean()) - 1e-12
                for signs in product([-1, 1], repeat=len(d))
            ]
        )
        assert pair.raw_p_value == pytest.approx(exact, abs=0.015)
        assert pair.p_value >= pair.raw_p_value
        assert " > " not in pair.result_pretty_text


def test_paired_sign_ignores_zeros_and_reports_exact_interval():
    df = pd.DataFrame({"a": [5.0] * 40, "b": [4.0] * 30 + [6.0] * 5 + [5.0] * 5})
    result = dep(df, list(df), method="sign", outcome_type="numeric")
    ref = stats.binomtest(30, 35)
    assert result.omnibus_p_value == pytest.approx(ref.pvalue)
    pair = result.comparisons[0]
    assert pair.effect_size == pytest.approx(30 / 35)
    assert pair.confidence_interval == pytest.approx(tuple(ref.proportion_ci()))


def test_identical_pairs_and_degenerate_means_are_distinct():
    x = np.arange(30.0)
    assert dep(pd.DataFrame({"a": x, "b": x}), ["a", "b"]).omnibus_p_value == 1
    result = dep(pd.DataFrame({"a": x, "b": x + 1}), ["a", "b"])
    assert result.status == "degenerate"
    assert result.omnibus_p_value is None
    assert "not significant" not in result.info


def test_all_nonsignificant_comparisons_remain_available():
    x = np.linspace(-2, 2, 40)
    result = ind(pd.DataFrame({"x": np.tile(x, 3), "g": np.repeat(["A", "B", "C"], 40)}), "x", "g")
    assert result.omnibus_p_value == 1
    assert len(result.comparisons) == 3
    assert not result.significant_results
    assert "vs" in format_results_as_table([result])
    assert format_results_as_table([result], show_only_significant_results=True) == ""


@pytest.mark.parametrize("minimum", [True, 0, -1, 1, 2.5, np.nan])
def test_minimum_sample_validation(minimum):
    with pytest.raises(ValueError, match="min_sample_size"):
        ind(independent(), "x", "g", min_sample_size=minimum)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "unknown"},
        {"outcome_type": "unknown"},
        {"n_resamples": 0},
        {"random_state": -1},
        {"random_state": True},
    ],
)
def test_option_validation(kwargs):
    with pytest.raises(ValueError):
        ind(independent(), "x", "g", **kwargs)


@pytest.mark.parametrize("columns", [[], ["a"], ["a", "a"]])
def test_condition_validation(columns):
    with pytest.raises(ValueError):
        dep(pd.DataFrame({"a": np.arange(30)}), columns)


def test_missing_complete_pairs_counted_without_mutating_data():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
    df.loc[0, "a"] = np.nan
    df.loc[1, "b"] = np.nan
    original = df.copy(deep=True)
    result = dep(df, list(df))
    assert result.excluded_rows == 2
    assert result.sample_size == 38
    pd.testing.assert_frame_equal(df, original)


def test_category_unused_levels_and_label_order_do_not_change_effects():
    df = independent()
    a = ind(df, "x", "g", method="rank")
    df.g = pd.Categorical(df.g, categories=["C", "unused", "B", "A"])
    b = ind(df, "x", "g", method="rank")
    assert a.comparisons == b.comparisons


def test_explicit_long_aggregation_and_collision_detection():
    df = pd.DataFrame({"id": [1, 1, 1], "condition": ["A", "A", "B"], "value": [10, 20, 40]})
    wide = convert_long_to_wide(df, "id", "condition", aggregation="mean")
    assert wide.value_A.iloc[0] == 15
    df = pd.DataFrame({"id": [1, 1], "condition": ["b_c", "c"], "a": [1, 2], "a_b": [3, 4]})
    with pytest.raises(ValueError, match="collide"):
        convert_long_to_wide(df, "id", "condition")


def test_pvalue_display_and_serialization():
    result = ind(independent(), "x", "g")
    assert "0.000" not in format_results_as_table([result])
    assert "NaN" not in result.model_dump_json()
    assert "Infinity" not in result.model_dump_json()


@pytest.mark.parametrize("kwargs", [{"method": []}, {"outcome_type": []}])
def test_invalid_option_types_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ind(independent(), "x", "g", **kwargs)


@pytest.mark.parametrize("columns", ["ab", None, 7])
def test_invalid_condition_list_types(columns):
    with pytest.raises(ValueError):
        dep(pd.DataFrame({"a": np.arange(30), "b": np.arange(30)}), columns)


def test_empty_inputs_and_too_few_observed_groups():
    empty = pd.DataFrame({"x": pd.Series(dtype=float), "g": pd.Series(dtype=str)})
    assert ind(empty, "x", "g").status == "insufficient_data"
    assert dep(pd.DataFrame(columns=["a", "b"]), ["a", "b"]).status == "insufficient_data"
    with pytest.raises(ValueError, match="two observed"):
        ind(independent().assign(g="one"), "x", "g")


def test_invalid_design_methods_and_binary_options():
    with pytest.raises(ValueError):
        ind(independent(), "x", "g", method="sign")
    df = pd.DataFrame(np.arange(120).reshape(40, 3), columns=["a", "b", "c"])
    with pytest.raises(ValueError):
        dep(df, list(df), method="anova")
    with pytest.raises(ValueError):
        dep(df, list(df), method="sign")
    with pytest.raises(ValueError):
        ind(independent(), "x", "g", outcome_type="numeric", positive_value=1)
    with pytest.raises(ValueError):
        ind(independent(), "x", "g", outcome_type="binary")


def test_paired_legacy_auto_paths(dependent_normal_paired, dependent_dichotomous):
    with pytest.warns(FutureWarning):
        result = dep(dependent_normal_paired, list(dependent_normal_paired), method="auto")
    assert result.test_name == "Paired t-test"
    strings = dependent_dichotomous.replace({False: "no", True: "yes"})
    a = dep(dependent_dichotomous, list(dependent_dichotomous))
    b = dep(strings, list(strings))
    assert a.omnibus_p_value == b.omnibus_p_value


def test_missing_group_all_binary_and_degenerate_numeric_are_not_nan():
    df = pd.DataFrame({"x": [False] * 50 + [True] * 50, "g": ["A"] * 50 + [None] * 50})
    with pytest.raises(ValueError):
        ind(df, "x", "g")
    df = pd.DataFrame({"x": [3.0] * 50 + [9.0] * 50, "g": ["A"] * 50 + ["B"] * 50})
    result = ind(df, "x", "g")
    assert result.status == "degenerate"
    assert result.omnibus_p_value is None
    assert "nan" not in result.model_dump_json().lower()


def test_rank_minimum_and_top_level_permutation_metadata():
    df = pd.DataFrame({"x": [2, 3, 4, 7, 8, 9], "g": ["A"] * 3 + ["B"] * 3})
    assert ind(df, "x", "g", method="rank", min_sample_size=2).status == "degenerate"
    rng = np.random.default_rng(33)
    paired = pd.DataFrame(rng.exponential(size=(30, 3)), columns=["a", "b", "c"])
    result = dep(paired, list(paired), method="rank", n_resamples=99, random_state=9)
    assert "permutation" in result.test_name
    assert any("seed 9" in note for note in result.notes)
    assert len(result.comparisons) == 3


def test_all_identical_numeric_rank_and_sign():
    df = pd.DataFrame({"a": [3.0] * 30, "b": [3.0] * 30, "c": [3.0] * 30})
    assert dep(df, list(df), method="rank").omnibus_p_value == 1
    assert dep(df, ["a", "b"], method="rank").omnibus_p_value == 1
    sign = dep(df, ["a", "b"], method="sign")
    assert sign.omnibus_p_value == 1
    assert sign.comparisons[0].effect_size is None
    assert sign.comparisons[0].confidence_interval is None


def test_direct_helpers_reject_invalid_inputs():
    df = independent()
    dirty = pd.concat([df, pd.DataFrame({"x": [2.0], "g": [None]})])
    with pytest.raises(ValueError):
        st.get_oneway_anova_significance(dirty, "g", "x")
    with pytest.raises(ValueError):
        st.get_wilcoxon_results(
            pd.DataFrame(np.ones((4, 3)), columns=["a", "b", "c"]), ["a", "b", "c"], 0.05
        )
    with pytest.raises(ValueError):
        st.get_friedman_test(pd.DataFrame(np.ones((4, 2)), columns=["a", "b"]), ["a", "b"])
    with pytest.raises(ValueError):
        st.normalize_binary(pd.DataFrame({"a": [0.0, np.inf]}), ["a"], positive_value=np.inf)


def test_pivot_missing_keys_and_formatter_identifier_validation():
    df = pd.DataFrame({"id": [1, None], "condition": ["A", "B"], "x": [3, 4]})
    with pytest.raises(ValueError):
        convert_long_to_wide(df, "id", "condition")
    with pytest.raises(ValueError):
        convert_long_to_wide(df.drop(columns="x").dropna(), "id", "condition")
    with pytest.raises(ValueError):
        format_results_as_table([ind(independent(), "x", "g")], identifiers_list=[])
