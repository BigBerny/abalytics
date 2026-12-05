import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def independent_normal_equal_var():
    """Two groups, normally distributed, equal variances, different means."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "value": np.concatenate([np.random.normal(10, 2, n), np.random.normal(12, 2, n)]),
            "group": ["A"] * n + ["B"] * n,
        }
    )


@pytest.fixture
def independent_normal_unequal_var():
    """Two groups, normally distributed, very different variances."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "value": np.concatenate([np.random.normal(10, 1, n), np.random.normal(12, 8, n)]),
            "group": ["A"] * n + ["B"] * n,
        }
    )


@pytest.fixture
def independent_nonnormal():
    """Two groups, non-normal (exponential), different distributions."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "value": np.concatenate([np.random.exponential(2, n), np.random.exponential(5, n)]),
            "group": ["A"] * n + ["B"] * n,
        }
    )


@pytest.fixture
def independent_nonnormal_unequal_var():
    """Two groups, non-normal AND unequal variances — the critical Bug 3 case."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "value": np.concatenate([np.random.exponential(1, n), np.random.exponential(10, n)]),
            "group": ["A"] * n + ["B"] * n,
        }
    )


@pytest.fixture
def dichotomous_data():
    """Two groups with different proportions of a boolean variable."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "converted": [True] * 40 + [False] * 60 + [True] * 20 + [False] * 80,
            "group": ["A"] * 100 + ["B"] * 100,
        }
    )


@pytest.fixture
def dependent_normal_paired():
    """Paired data with normally distributed differences."""
    np.random.seed(42)
    n = 100
    base = np.random.normal(50, 10, n)
    return pd.DataFrame(
        {
            "pre": base,
            "post": base + np.random.normal(5, 3, n),
        }
    )


@pytest.fixture
def dependent_identical_paired():
    """Paired data with no difference (same values + tiny noise)."""
    np.random.seed(42)
    n = 100
    base = np.random.normal(50, 10, n)
    return pd.DataFrame(
        {
            "var1": base,
            "var2": base + np.random.normal(0, 0.001, n),
        }
    )


@pytest.fixture
def dependent_dichotomous():
    """Paired dichotomous data for McNemar test."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "before": np.random.choice([True, False], size=n, p=[0.3, 0.7]),
            "after": np.random.choice([True, False], size=n, p=[0.6, 0.4]),
        }
    )


@pytest.fixture
def small_sample_data():
    """Data with sample sizes below default min_sample_size=25."""
    return pd.DataFrame(
        {
            "value": [1, 2, 3, 4, 5, 6, 7, 8],
            "group": ["A", "A", "A", "A", "B", "B", "B", "B"],
        }
    )
