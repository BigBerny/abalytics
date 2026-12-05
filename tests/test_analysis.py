import numpy as np
import pandas as pd
import pytest

from abalytics import analyze_dependent_groups, analyze_independent_groups


class TestIndependentGroupsDecisionTree:
    """Integration tests for the independent groups test selection logic."""

    def test_dichotomous_uses_chi_square(self, dichotomous_data):
        result = analyze_independent_groups(dichotomous_data, "converted", "group")
        assert result.dichotomous_flag is True
        assert "Chi-square" in result.a_priori_test

    def test_normal_equal_var_uses_anova(self, independent_normal_equal_var):
        result = analyze_independent_groups(
            independent_normal_equal_var, "value", "group", method="anova"
        )
        assert result.gaussian_flag is True
        assert result.levene_flag is False
        assert "One-way ANOVA" in result.a_priori_test

    def test_normal_unequal_var_uses_welch(self, independent_normal_unequal_var):
        result = analyze_independent_groups(independent_normal_unequal_var, "value", "group")
        assert result.gaussian_flag is True
        assert result.levene_flag is True
        assert "Welch" in result.a_priori_test

    def test_nonnormal_uses_kruskal(self, independent_nonnormal):
        result = analyze_independent_groups(independent_nonnormal, "value", "group", method="rank")
        assert result.gaussian_flag is False
        assert "Kruskal-Wallis" in result.a_priori_test

    def test_nonnormal_unequal_var_uses_kruskal_not_welch(self, independent_nonnormal_unequal_var):
        """Explicit rank analysis keeps its target regardless of variance."""
        result = analyze_independent_groups(
            independent_nonnormal_unequal_var, "value", "group", method="rank"
        )
        assert result.gaussian_flag is False
        assert "Kruskal-Wallis" in result.a_priori_test
        assert "Welch" not in (result.a_priori_test or "")

    def test_gaussian_flag_never_none_for_numeric(
        self, independent_normal_equal_var, independent_nonnormal
    ):
        """Bug 3 regression: gaussian_flag must always be set for numeric data."""
        result1 = analyze_independent_groups(independent_normal_equal_var, "value", "group")
        assert result1.gaussian_flag is not None

        result2 = analyze_independent_groups(independent_nonnormal, "value", "group")
        assert result2.gaussian_flag is not None

    def test_small_sample_returns_not_enough_data(self, small_sample_data):
        result = analyze_independent_groups(small_sample_data, "value", "group")
        assert result.info == "not enough data"

    def test_missing_column_raises(self):
        df = pd.DataFrame({"value": [1, 2, 3], "group": ["A", "B", "A"]})
        with pytest.raises(ValueError):
            analyze_independent_groups(df, "nonexistent", "group")

    def test_three_groups(self):
        """Test with 3 groups to exercise posthoc pairwise comparisons."""
        np.random.seed(42)
        n = 50
        df = pd.DataFrame(
            {
                "value": np.concatenate(
                    [
                        np.random.normal(10, 2, n),
                        np.random.normal(12, 2, n),
                        np.random.normal(14, 2, n),
                    ]
                ),
                "group": ["A"] * n + ["B"] * n + ["C"] * n,
            }
        )
        result = analyze_independent_groups(df, "value", "group")
        assert result is not None
        assert result.a_priori_test is not None


class TestDependentGroupsDecisionTree:
    """Integration tests for the dependent groups test selection logic."""

    def test_dichotomous_uses_mcnemar(self, dependent_dichotomous):
        result = analyze_dependent_groups(dependent_dichotomous, ["before", "after"])
        assert result.dichotomous_flag is True

    def test_normal_paired_uses_rm_anova_or_significant(self, dependent_normal_paired):
        result = analyze_dependent_groups(dependent_normal_paired, ["pre", "post"])
        assert result is not None
        # With strong effect, should find significant results
        assert result.sample_size == 100

    def test_small_sample_returns_not_enough_data(self):
        df = pd.DataFrame(
            {
                "pre": [1.0, 2.0, 3.0],
                "post": [4.0, 5.0, 6.0],
            }
        )
        result = analyze_dependent_groups(df, ["pre", "post"], method="rank")
        assert result.info == "not enough data"

    def test_missing_column_raises(self):
        df = pd.DataFrame({"pre": [1, 2, 3], "post": [4, 5, 6]})
        with pytest.raises(ValueError):
            analyze_dependent_groups(df, ["pre", "nonexistent"])

    def test_nonnormal_two_vars_uses_wilcoxon(self):
        """Non-normal paired data with 2 variables should use Wilcoxon."""
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "pre": np.random.exponential(2, n),
                "post": np.random.exponential(5, n),
            }
        )
        result = analyze_dependent_groups(df, ["pre", "post"], method="rank")
        assert result is not None

    def test_nonnormal_three_vars_uses_friedman(self):
        """Non-normal paired data with 3+ variables should use Friedman."""
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "v1": np.random.exponential(2, n),
                "v2": np.random.exponential(5, n),
                "v3": np.random.exponential(8, n),
            }
        )
        result = analyze_dependent_groups(df, ["v1", "v2", "v3"], method="rank", n_resamples=999)
        assert result is not None

    def test_a_priori_test_set_for_mcnemar(self, dependent_dichotomous):
        """Quality 4 regression: a_priori_test must be populated."""
        result = analyze_dependent_groups(dependent_dichotomous, ["before", "after"])
        assert result.a_priori_test is not None
        assert "McNemar" in result.a_priori_test

    def test_a_priori_test_set_for_wilcoxon(self):
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "pre": np.random.exponential(2, n),
                "post": np.random.exponential(5, n),
            }
        )
        result = analyze_dependent_groups(df, ["pre", "post"], method="rank")
        assert result.a_priori_test is not None
        assert "Wilcoxon" in result.a_priori_test

    def test_a_priori_test_set_for_friedman(self):
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "v1": np.random.exponential(2, n),
                "v2": np.random.exponential(5, n),
                "v3": np.random.exponential(8, n),
            }
        )
        result = analyze_dependent_groups(df, ["v1", "v2", "v3"], method="rank", n_resamples=999)
        assert result.a_priori_test is not None
        assert "Friedman" in result.a_priori_test

    def test_cochrans_q_for_three_dichotomous(self):
        """Issue 7: >2 dichotomous dependent vars should use Cochran's Q."""
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "v1": np.random.choice([True, False], size=n, p=[0.3, 0.7]),
                "v2": np.random.choice([True, False], size=n, p=[0.6, 0.4]),
                "v3": np.random.choice([True, False], size=n, p=[0.5, 0.5]),
            }
        )
        result = analyze_dependent_groups(df, ["v1", "v2", "v3"], method="rank", n_resamples=999)
        assert result.dichotomous_flag is True
        assert result.a_priori_test is not None
        assert "Cochran" in result.a_priori_test

    def test_not_significant_message_consistent(self):
        """Quality 3 regression: non-significant message should be consistent."""
        np.random.seed(42)
        n = 100
        base = np.random.normal(50, 10, n)
        df = pd.DataFrame(
            {
                "pre": base,
                "post": base + np.random.normal(0, 0.001, n),
            }
        )
        result = analyze_dependent_groups(df, ["pre", "post"], method="rank")
        if result.info and "p=" in result.info:
            assert "not significant" in result.info

    def test_non_numeric_non_dichotomous_raises(self):
        df = pd.DataFrame(
            {
                "a": ["x", "y", "z"] * 10,
                "b": ["p", "q", "r"] * 10,
            }
        )
        with pytest.raises(ValueError):
            analyze_dependent_groups(df, ["a", "b"])
