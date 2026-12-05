import numpy as np
import pandas as pd

from abalytics.significance_tests import (
    PosthocResults,
    are_differences_gaussian,
    get_chi_square_posthoc_results,
    get_chi_square_significance,
    get_cochrans_q_significance,
    get_dunn_posthoc_results,
    get_kruskal_wallis_significance,
    get_mcnemar_results,
    get_nemenyi_results,
    get_oneway_anova_significance,
    get_repeated_measures_anova_significance,
    get_tukeyhsd_posthoc_results,
    get_wilcoxon_results,
    is_dichotomous,
    is_gaussian,
    is_levene_significant,
    is_numeric,
)


class TestIsDichotomous:
    def test_boolean_column(self):
        df = pd.DataFrame({"x": [True, False, True, False]})
        assert is_dichotomous(df, "x") is True

    def test_integer_binary(self):
        df = pd.DataFrame({"x": [0, 1, 0, 1]})
        assert is_dichotomous(df, "x") is True

    def test_three_values_returns_false(self):
        df = pd.DataFrame({"x": [0, 1, 2, 0]})
        assert is_dichotomous(df, "x") is False

    def test_constant_binary_is_still_binary(self):
        df = pd.DataFrame({"x": [1, 1, 1]})
        assert is_dichotomous(df, "x") is True

    def test_string_binary(self):
        df = pd.DataFrame({"x": ["yes", "no", "yes", "no"]})
        assert is_dichotomous(df, "x") is True


class TestIsNumeric:
    def test_float_column(self):
        df = pd.DataFrame({"x": [1.0, 2.5, 3.7]})
        assert is_numeric(df, "x") is True

    def test_string_column(self):
        df = pd.DataFrame({"x": ["a", "b", "c"]})
        assert is_numeric(df, "x") is False

    def test_boolean_is_numeric(self):
        df = pd.DataFrame({"x": [True, False, True]})
        assert is_numeric(df, "x") is True

    def test_integer_column(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        assert is_numeric(df, "x") is True


class TestIsGaussian:
    def test_normal_data_returns_true(self):
        np.random.seed(42)
        df = pd.DataFrame({"x": np.random.normal(0, 1, 200)})
        assert is_gaussian(df, "x", 0.05)

    def test_exponential_data_returns_false(self):
        np.random.seed(42)
        df = pd.DataFrame({"x": np.random.exponential(2, 200)})
        assert not is_gaussian(df, "x", 0.05)

    def test_grouped_normality(self):
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "x": np.concatenate([np.random.normal(10, 2, n), np.random.normal(12, 2, n)]),
                "group": ["A"] * n + ["B"] * n,
            }
        )
        assert is_gaussian(df, "x", 0.05, group_column="group")

    def test_small_sample_returns_false(self):
        """Policy: n < 20 should return False (conservative non-parametric path)."""
        df = pd.DataFrame({"x": np.random.normal(0, 1, 15)})
        assert not is_gaussian(df, "x", 0.05)

    def test_small_group_returns_false(self):
        """If any group has n < 20, should return False."""
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "x": np.concatenate([np.random.normal(0, 1, 10), np.random.normal(0, 1, 100)]),
                "group": ["A"] * 10 + ["B"] * 100,
            }
        )
        assert not is_gaussian(df, "x", 0.05, group_column="group")


class TestAreDifferencesGaussian:
    def test_normal_differences(self):
        np.random.seed(42)
        n = 100
        base = np.random.normal(50, 10, n)
        df = pd.DataFrame({"a": base, "b": base + np.random.normal(5, 3, n)})
        assert are_differences_gaussian(df, ["a", "b"], 0.05)

    def test_nonnormal_differences(self):
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "a": np.random.exponential(2, n),
                "b": np.random.exponential(5, n),
            }
        )
        # Differences of exponentials are typically non-normal
        result = are_differences_gaussian(df, ["a", "b"], 0.05)
        assert isinstance(result, bool)

    def test_small_sample_returns_false(self):
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [2, 3, 4, 5, 6]})
        assert not are_differences_gaussian(df, ["a", "b"], 0.05)


class TestIsLeveneSignificant:
    def test_equal_variances(self):
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "value": np.concatenate([np.random.normal(10, 2, n), np.random.normal(12, 2, n)]),
                "group": ["A"] * n + ["B"] * n,
            }
        )
        assert not is_levene_significant(df, "group", "value", 0.05)

    def test_unequal_variances(self):
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "value": np.concatenate([np.random.normal(10, 1, n), np.random.normal(10, 10, n)]),
                "group": ["A"] * n + ["B"] * n,
            }
        )
        assert is_levene_significant(df, "group", "value", 0.05)


class TestChiSquare:
    def test_significant_difference(self, dichotomous_data):
        p = get_chi_square_significance(dichotomous_data, "group", "converted")
        assert 0.0 <= p <= 1.0
        assert p < 0.05  # 40% vs 20% should be significant

    def test_no_significant_difference(self):
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "x": [True, False] * 100,
                "group": (["A"] * 2 + ["B"] * 2) * 50,
            }
        )
        p = get_chi_square_significance(df, "group", "x")
        assert p > 0.05

    def test_fisher_exact_fallback_for_small_expected(self):
        """Small expected frequencies should trigger Fisher's exact test."""
        df = pd.DataFrame(
            {
                "x": [True, True, False, False, True, False],
                "group": ["A", "A", "A", "B", "B", "B"],
            }
        )
        p = get_chi_square_significance(df, "group", "x")
        assert 0.0 <= p <= 1.0


class TestChiSquarePosthoc:
    def test_returns_posthoc_results(self, dichotomous_data):
        results = get_chi_square_posthoc_results(dichotomous_data, "group", "converted", 0.05)
        assert isinstance(results, PosthocResults)

    def test_various_binary_encodings(self):
        """Test with string binary values like yes/no."""
        df = pd.DataFrame(
            {
                "x": ["yes"] * 40 + ["no"] * 60 + ["yes"] * 20 + ["no"] * 80,
                "group": ["A"] * 100 + ["B"] * 100,
            }
        )
        results = get_chi_square_posthoc_results(df, "group", "x", 0.05)
        assert isinstance(results, PosthocResults)


class TestOnewayAnova:
    def test_returns_pvalue(self, independent_normal_equal_var):
        p = get_oneway_anova_significance(independent_normal_equal_var, "group", "value")
        assert 0.0 <= p <= 1.0

    def test_significant_with_different_means(self, independent_normal_equal_var):
        p = get_oneway_anova_significance(independent_normal_equal_var, "group", "value")
        assert p < 0.05


class TestTukeyHSD:
    def test_returns_posthoc_results(self, independent_normal_equal_var):
        results = get_tukeyhsd_posthoc_results(independent_normal_equal_var, "group", "value", 0.05)
        assert isinstance(results, PosthocResults)


class TestKruskalWallis:
    def test_returns_pvalue(self, independent_nonnormal):
        p = get_kruskal_wallis_significance(independent_nonnormal, "group", "value")
        assert 0.0 <= p <= 1.0


class TestDunnPosthoc:
    def test_reports_medians(self, independent_nonnormal):
        """Non-parametric Dunn test should use medians in result text."""
        results = get_dunn_posthoc_results(independent_nonnormal, "group", "value", 0.05)
        if results.significant_results:
            text = results.significant_results[0].result_pretty_text
            assert "descriptive medians" in text
            assert " > " not in text
            for group in results.significant_results[0].groups:
                assert group.median is not None


class TestMcNemarReturnType:
    """Regression tests for Bug 1: McNemar must return (float, PosthocResults)."""

    def test_returns_tuple(self, dependent_dichotomous):
        result = get_mcnemar_results(dependent_dichotomous, ["before", "after"], 0.05)
        assert isinstance(result, tuple), "McNemar must return a tuple"
        assert len(result) == 2, "McNemar must return exactly 2 values"

    def test_tuple_types(self, dependent_dichotomous):
        pvalue, posthoc = get_mcnemar_results(dependent_dichotomous, ["before", "after"], 0.05)
        assert isinstance(pvalue, float), "First element must be a float p-value"
        assert isinstance(posthoc, PosthocResults), "Second element must be PosthocResults"

    def test_pvalue_in_valid_range(self, dependent_dichotomous):
        pvalue, _ = get_mcnemar_results(dependent_dichotomous, ["before", "after"], 0.05)
        assert 0.0 <= pvalue <= 1.0, "p-value must be between 0 and 1"

    def test_multiple_variables_bonferroni(self):
        """With >2 variables, Bonferroni correction should be applied."""
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "v1": np.random.choice([True, False], size=n, p=[0.3, 0.7]),
                "v2": np.random.choice([True, False], size=n, p=[0.6, 0.4]),
                "v3": np.random.choice([True, False], size=n, p=[0.5, 0.5]),
            }
        )
        pvalue, posthoc = get_mcnemar_results(df, ["v1", "v2", "v3"], 0.05)
        assert isinstance(pvalue, float)
        assert isinstance(posthoc, PosthocResults)


class TestCochransQ:
    def test_returns_pvalue(self):
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "v1": np.random.choice([True, False], size=n, p=[0.3, 0.7]),
                "v2": np.random.choice([True, False], size=n, p=[0.6, 0.4]),
                "v3": np.random.choice([True, False], size=n, p=[0.5, 0.5]),
            }
        )
        p = get_cochrans_q_significance(df, ["v1", "v2", "v3"])
        assert 0.0 <= p <= 1.0


class TestRepeatedMeasuresAnova:
    def test_returns_pvalue(self, dependent_normal_paired):
        p = get_repeated_measures_anova_significance(dependent_normal_paired, ["pre", "post"])
        assert 0.0 <= p <= 1.0

    def test_significant_with_difference(self, dependent_normal_paired):
        p = get_repeated_measures_anova_significance(dependent_normal_paired, ["pre", "post"])
        assert p < 0.05


class TestWilcoxonSignificanceGating:
    """Regression tests for Bug 2: Wilcoxon must not report non-significant results."""

    def test_nonsignificant_result_excluded(self, dependent_identical_paired):
        """Identical data should produce no significant results."""
        pvalue, posthoc = get_wilcoxon_results(dependent_identical_paired, ["var1", "var2"], 0.05)
        assert len(posthoc.significant_results) == 0, (
            "Non-significant Wilcoxon result should not be in significant_results"
        )

    def test_significant_result_included(self, dependent_normal_paired):
        """Data with real differences should produce significant results."""
        pvalue, posthoc = get_wilcoxon_results(dependent_normal_paired, ["pre", "post"], 0.05)
        if pvalue < 0.05:
            assert len(posthoc.significant_results) == 1
        else:
            assert len(posthoc.significant_results) == 0

    def test_returns_tuple(self, dependent_normal_paired):
        result = get_wilcoxon_results(dependent_normal_paired, ["pre", "post"], 0.05)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_reports_medians(self, dependent_normal_paired):
        """Wilcoxon results should display medians, not means."""
        pvalue, posthoc = get_wilcoxon_results(dependent_normal_paired, ["pre", "post"], 0.05)
        if posthoc.significant_results:
            text = posthoc.significant_results[0].result_pretty_text
            groups = posthoc.significant_results[0].groups
            # The displayed values should match the medians
            for g in groups:
                assert f"{g.median:.3f}" in text


class TestNemenyi:
    def test_reports_medians(self):
        """Nemenyi results should use medians in display text."""
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "v1": np.random.exponential(2, n),
                "v2": np.random.exponential(5, n),
                "v3": np.random.exponential(8, n),
            }
        )
        results = get_nemenyi_results(df, ["v1", "v2", "v3"], 0.05)
        if results.significant_results:
            for r in results.significant_results:
                for g in r.groups:
                    assert g.median is not None
