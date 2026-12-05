"""Statistical primitives and structured, multiplicity-aware pairwise results.

Every public posthoc helper retains all comparisons. ``significant_results`` is
only a convenience view. Numeric effects use the order of ``groups`` (first minus
second); descriptive medians never determine the direction of a rank test.
"""

from itertools import combinations
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from pingouin import pairwise_gameshowell, rm_anova, welch_anova
from pydantic import BaseModel, Field, field_validator
from scikit_posthocs import posthoc_dunn, posthoc_nemenyi_friedman
from scipy import stats
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from .validation import (
    binary_mapping,
    normalize_binary,
    numeric_frame,
    validate_alpha,
    validate_columns,
    validate_options,
)


class GroupResult(BaseModel):
    name: str
    sample_size: int
    mean: float
    median: Optional[float] = None

    @field_validator("name", mode="before")
    @classmethod
    def display_name(cls, value):
        return str(value)


class PosthocResult(BaseModel):
    analysis_method: str
    result_pretty_text: str
    p_value: float  # Backwards-compatible name: always the adjusted p-value.
    groups: List[GroupResult]
    raw_p_value: Optional[float] = None
    adjusted_p_value: Optional[float] = None
    correction_method: str = "none"
    family_size: int = 1
    significant: bool = False
    effect_name: Optional[str] = None
    effect_size: Optional[float] = None
    confidence_interval: Optional[Tuple[float, float]] = None
    confidence_level: Optional[float] = None
    ci_method: Optional[str] = None
    ci_scope: Optional[str] = None


class PosthocResults(BaseModel):
    significant_results: List[PosthocResult] = Field(default_factory=list)
    comparisons: List[PosthocResult] = Field(default_factory=list)

    def add_result(
        self,
        analysis_method,
        result_pretty_text,
        p_value,
        groups_info,
        *,
        alpha=0.05,
        raw_p_value=None,
        correction_method="none",
        family_size=1,
        **effect,
    ):
        validate_alpha(alpha)
        p_value = finite_pvalue(p_value)
        result = PosthocResult(
            analysis_method=analysis_method,
            result_pretty_text=result_pretty_text,
            p_value=p_value,
            adjusted_p_value=p_value,
            raw_p_value=None if raw_p_value is None else finite_pvalue(raw_p_value),
            correction_method=correction_method,
            family_size=family_size,
            significant=p_value < alpha,
            groups=[GroupResult(**g) for g in groups_info],
            **effect,
        )
        self.comparisons.append(result)
        if result.significant:
            self.significant_results.append(result)


class DegenerateDataError(ValueError):
    """A test cannot estimate its sampling variability from these observations."""


def finite_pvalue(value):
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise DegenerateDataError(
            "Statistical test returned an undefined p-value; check variation and sample sizes."
        )
    return value


def format_pvalue(value):
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def is_dichotomous(df, variable):
    """Recognize boolean/0-1 and conventional string binary encodings, including constants."""
    return binary_mapping(df[variable]) is not None


def is_numeric(df, variable):
    return pd.api.types.is_numeric_dtype(df[variable]) and not pd.api.types.is_complex_dtype(
        df[variable]
    )


def _normal(values, alpha):
    values = np.asarray(values, dtype=float)
    if len(values) < 20 or not np.isfinite(values).all() or np.ptp(values) == 0:
        return False
    p = stats.normaltest(values).pvalue
    return bool(np.isfinite(p) and p >= alpha)


def is_gaussian(df, variable, p_value_threshold, group_column=None):
    """A non-rejection diagnostic, not proof of normality. n<20 returns False."""
    validate_alpha(p_value_threshold)
    if group_column is not None:
        return all(
            _normal(x, p_value_threshold) for _, x in _independent(df, group_column, variable)
        )
    return _normal(df[variable].dropna(), p_value_threshold)


def are_differences_gaussian(df, variables, p_value_threshold):
    validate_alpha(p_value_threshold)
    data = _paired(df, variables)
    return all(_normal(data[a] - data[b], p_value_threshold) for a, b in combinations(data, 2))


def _independent(df, group_column, variable):
    validate_columns(df, [group_column, variable])
    if df[[group_column, variable]].isna().any().any():
        raise ValueError("Remove missing group labels and outcomes before testing.")
    values = numeric_frame(df[[variable]])[variable].to_numpy()
    codes, labels = pd.factorize(df[group_column], sort=False)
    if len(labels) < 2:
        raise ValueError("At least two observed groups are required.")
    names = [str(x) for x in labels]
    if len(set(names)) != len(names):
        names = [repr(x) for x in labels]
    return [(name, values[codes == i]) for i, name in enumerate(names)]


def _paired(df, variables):
    validate_columns(df, variables)
    if len(variables) < 2:
        raise ValueError("At least two distinct conditions are required.")
    data = numeric_frame(df[variables]).reset_index(drop=True)
    if len(data) < 2:
        raise ValueError("At least two complete paired observations are required.")
    return data


def _long(samples):
    # Internal names/codes avoid collisions with user labels and column names.
    return pd.DataFrame(
        {
            "value": np.concatenate([x for _, x in samples]),
            "group": np.repeat(np.arange(len(samples)), [len(x) for _, x in samples]),
        }
    )


def _info(name, x):
    return {
        "name": str(name),
        "sample_size": len(x),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
    }


def _summary(groups, rank=False, binary=False):
    a, b = groups
    if rank:
        return (
            f"{a['name']} vs {b['name']}: rank comparison "
            f"(descriptive medians {a['median']:.3f}, {b['median']:.3f})"
        )
    if binary:
        return (
            f"{a['name']} ({a['mean']:.1%}) vs {b['name']} ({b['mean']:.1%}): positive-event rates"
        )
    return f"{a['name']} ({a['mean']:.3f}) vs {b['name']} ({b['mean']:.3f}): means"


def _mean_interval(a, b, alpha, family, paired=False):
    if paired:
        d = a - b
        se, dof = stats.sem(d), len(d) - 1
    else:
        va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
        se = np.sqrt(va + vb)
        dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if se else np.inf
    effect = float(np.mean(a) - np.mean(b))
    margin = float(stats.t.ppf(1 - alpha / (2 * family), dof) * se)
    return dict(
        effect_name="mean difference",
        effect_size=effect,
        confidence_interval=(effect - margin, effect + margin),
        confidence_level=1 - alpha,
        ci_method="Bonferroni paired t" if paired else "Bonferroni Welch t",
        ci_scope="familywise",
    )


def _proportion_interval(a, b, alpha, family):
    # Exact marginal binomial intervals + union bound; valid for paired or independent samples.
    la, ua = proportion_confint(int(np.sum(a)), len(a), alpha=alpha / (2 * family), method="beta")
    lb, ub = proportion_confint(int(np.sum(b)), len(b), alpha=alpha / (2 * family), method="beta")
    return dict(
        effect_name="positive-event probability difference",
        effect_size=float(np.mean(a) - np.mean(b)),
        confidence_interval=(float(la - ub), float(ua - lb)),
        confidence_level=1 - alpha,
        ci_method="Clopper-Pearson marginal bounds with Bonferroni union bound",
        ci_scope="familywise",
    )


def _column(table, old, new):
    key = new if new in table else old
    if key not in table or len(table) == 0:
        raise DegenerateDataError("ANOVA could not estimate a finite p-value.")
    return finite_pvalue(table[key].iloc[0])


def is_levene_significant(df, group_column, variable, p_value_threshold):
    validate_alpha(p_value_threshold)
    samples = [x for _, x in _independent(df, group_column, variable)]
    if all(np.ptp(x) == 0 for x in samples):
        return False
    with np.errstate(divide="ignore", invalid="ignore"):
        p = stats.levene(*samples).pvalue
    return bool(np.isfinite(p) and p < p_value_threshold)


def _check_variances(samples):
    if any(len(x) < 2 or np.var(x, ddof=1) == 0 for _, x in samples):
        raise DegenerateDataError(
            "Mean tests require at least two observations and positive variance in every group."
        )


def get_welch_anova_significance(df, group_column, variable):
    samples = _independent(df, group_column, variable)
    _check_variances(samples)
    return _column(welch_anova(data=_long(samples), dv="value", between="group"), "p-unc", "p_unc")


def get_oneway_anova_significance(df, group_column, variable):
    samples = _independent(df, group_column, variable)
    if all(np.ptp(x) == 0 for _, x in samples):
        raise DegenerateDataError(
            "ANOVA cannot estimate within-group variance from constant groups."
        )
    return finite_pvalue(stats.f_oneway(*[x for _, x in samples]).pvalue)


def get_kruskal_wallis_significance(df, group_column, variable):
    samples = _independent(df, group_column, variable)
    if np.ptp(np.concatenate([x for _, x in samples])) == 0:
        return 1.0
    return finite_pvalue(stats.kruskal(*[x for _, x in samples]).pvalue)


def get_games_howell_posthoc_results(df, group_column, variable, p_value_threshold):
    validate_alpha(p_value_threshold)
    samples = _independent(df, group_column, variable)
    _check_variances(samples)
    table = pairwise_gameshowell(data=_long(samples), dv="value", between="group")
    result, family = PosthocResults(), len(table)
    for _, row in table.iterrows():
        na, a = samples[int(row["A"])]
        nb, b = samples[int(row["B"])]
        groups = [_info(na, a), _info(nb, b)]
        p = row["pval"]
        raw = stats.ttest_ind(a, b, equal_var=False).pvalue
        effect = _mean_interval(a, b, p_value_threshold, family)
        # Games-Howell simultaneous interval uses the same studentized range as its p-value.
        margin = (
            stats.studentized_range.ppf(1 - p_value_threshold, len(samples), row["df"])
            * row["se"]
            / np.sqrt(2)
        )
        delta = effect["effect_size"]
        effect.update(
            confidence_interval=(delta - margin, delta + margin),
            ci_method="Games-Howell studentized range",
        )
        result.add_result(
            "Games-Howell",
            _summary(groups),
            p,
            groups,
            alpha=p_value_threshold,
            raw_p_value=raw,
            correction_method="Games-Howell",
            family_size=family,
            **effect,
        )
    return result


def get_tukeyhsd_posthoc_results(df, group_column, variable, p_value_threshold):
    validate_alpha(p_value_threshold)
    samples = _independent(df, group_column, variable)
    data = _long(samples)
    tukey = pairwise_tukeyhsd(data.value, data.group, alpha=p_value_threshold)
    result = PosthocResults()
    pairs = list(combinations(range(len(samples)), 2))
    for i, (ia, ib) in enumerate(pairs):
        na, a = samples[ia]
        nb, b = samples[ib]
        groups = [_info(na, a), _info(nb, b)]
        lo, hi = tukey.confint[i]  # statsmodels reports second minus first.
        result.add_result(
            "Tukey HSD",
            _summary(groups),
            tukey.pvalues[i],
            groups,
            alpha=p_value_threshold,
            correction_method="Tukey HSD",
            family_size=len(pairs),
            effect_name="mean difference",
            effect_size=float(a.mean() - b.mean()),
            confidence_interval=(-float(hi), -float(lo)),
            confidence_level=1 - p_value_threshold,
            ci_method="Tukey HSD studentized range",
            ci_scope="familywise",
        )
    return result


def get_dunn_posthoc_results(df, group_column, variable, p_value_threshold):
    validate_alpha(p_value_threshold)
    samples = _independent(df, group_column, variable)
    data = _long(samples)
    pairs = list(combinations(range(len(samples)), 2))
    raw = (
        np.ones((len(samples), len(samples)))
        if np.ptp(data.value) == 0
        else posthoc_dunn(data, val_col="value", group_col="group", p_adjust=None).to_numpy()
    )
    adjusted = multipletests([raw[i, j] for i, j in pairs], method="holm")[1]
    result = PosthocResults()
    for (i, j), p in zip(pairs, adjusted):
        na, a = samples[i]
        nb, b = samples[j]
        groups = [_info(na, a), _info(nb, b)]
        superiority = stats.mannwhitneyu(a, b).statistic / (len(a) * len(b))
        result.add_result(
            "Dunn",
            _summary(groups, rank=True),
            p,
            groups,
            alpha=p_value_threshold,
            raw_p_value=raw[i, j],
            correction_method="holm",
            family_size=len(pairs),
            effect_name="probability first exceeds second (ties count half)",
            effect_size=float(superiority),
            ci_method="Not estimated for this descriptive rank effect",
        )
    return result


def _binary_table_p(table, n_resamples=9999, random_state=0):
    table = np.asarray(table, dtype=int)
    if np.any(table.sum(axis=0) == 0):
        return 1.0, "Constant binary outcome"
    chi, p, _, expected = stats.chi2_contingency(table)
    if (expected >= 5).all():
        return finite_pvalue(p), "Chi-square (Yates correction)" if table.shape == (
            2,
            2,
        ) else "Chi-square"
    if table.shape == (2, 2):
        return finite_pvalue(stats.fisher_exact(table).pvalue), "Fisher exact"
    # Conditional Monte Carlo with fixed row and column totals, available in SciPy >=1.12.
    observed = np.sum((table - expected) ** 2 / expected)
    rng, exceed = np.random.default_rng(random_state), 0
    for start in range(0, n_resamples, 256):
        count = min(256, n_resamples - start)
        draws = stats.random_table.rvs(
            table.sum(axis=1), table.sum(axis=0), size=count, random_state=rng
        )
        simulated = np.sum((draws - expected) ** 2 / expected, axis=(1, 2))
        exceed += np.count_nonzero(simulated >= observed - 1e-12)
    return (exceed + 1) / (n_resamples + 1), "Chi-square (conditional Monte Carlo)"


def get_chi_square_test(
    df, group_column, variable, *, positive_value=None, n_resamples=9999, random_state=0
):
    validate_options(0.05, n_resamples=n_resamples, random_state=random_state)
    data, _ = normalize_binary(df, [variable], positive_value)
    samples = _independent(data, group_column, variable)
    table = [[len(x) - int(x.sum()), int(x.sum())] for _, x in samples]
    return _binary_table_p(table, n_resamples, random_state)


def get_chi_square_significance(df, group_column, variable, **kwargs):
    return get_chi_square_test(df, group_column, variable, **kwargs)[0]


def get_chi_square_posthoc_results(
    df, group_column, variable, p_value_threshold, *, positive_value=None
):
    validate_alpha(p_value_threshold)
    data, _ = normalize_binary(df, [variable], positive_value)
    samples = _independent(data, group_column, variable)
    pairs = list(combinations(samples, 2))
    result = PosthocResults()
    for (na, a), (nb, b) in pairs:
        raw, method = _binary_table_p(
            [[len(a) - int(a.sum()), int(a.sum())], [len(b) - int(b.sum()), int(b.sum())]]
        )
        groups = [_info(na, a), _info(nb, b)]
        result.add_result(
            method,
            _summary(groups, binary=True),
            min(1, raw * len(pairs)),
            groups,
            alpha=p_value_threshold,
            raw_p_value=raw,
            correction_method="bonferroni",
            family_size=len(pairs),
            **_proportion_interval(a, b, p_value_threshold, len(pairs)),
        )
    return result


def _row_permutation_p(data, statistic, n_resamples, random_state):
    observed = statistic(data[None, :, :])[0]
    rng, exceed = np.random.default_rng(random_state), 0
    # Bound temporary arrays even for large experiments.
    batch = max(1, min(128, 1_000_000 // data.size))
    for start in range(0, n_resamples, batch):
        count = min(batch, n_resamples - start)
        order = rng.random((count, *data.shape)).argsort(axis=2)
        draws = np.take_along_axis(np.broadcast_to(data, (count, *data.shape)), order, axis=2)
        exceed += np.count_nonzero(statistic(draws) >= observed - 1e-12)
    return float((exceed + 1) / (n_resamples + 1))


def get_cochrans_q_test(
    df, variables_to_compare, *, positive_value=None, n_resamples=9999, random_state=0
):
    validate_options(0.05, n_resamples=n_resamples, random_state=random_state)
    data, _ = normalize_binary(df, variables_to_compare, positive_value)
    x = _paired(data, variables_to_compare).to_numpy()
    informative = x[np.ptp(x, axis=1) > 0]
    if len(informative) == 0:
        return 1.0, "Cochran's Q (no discordance)"
    if len(informative) < 25:
        # Row-constant subjects add the same quantity to each column; they cancel in Q.
        def statistic(draws):
            totals = draws.sum(axis=1)
            return np.sum((totals - totals.mean(axis=1, keepdims=True)) ** 2, axis=1)

        return _row_permutation_p(
            informative, statistic, n_resamples, random_state
        ), "Cochran's Q (within-subject permutation)"
    return finite_pvalue(cochrans_q(x).pvalue), "Cochran's Q"


def get_cochrans_q_significance(df, variables_to_compare, **kwargs):
    return get_cochrans_q_test(df, variables_to_compare, **kwargs)[0]


def get_mcnemar_results(
    df,
    variables_to_compare,
    p_value_threshold,
    *,
    positive_value=None,
    n_resamples=9999,
    random_state=0,
):
    validate_alpha(p_value_threshold)
    data, _ = normalize_binary(df, variables_to_compare, positive_value)
    data = _paired(data, variables_to_compare)
    pairs = list(combinations(data, 2))
    result = PosthocResults()
    pvalues = []
    for va, vb in pairs:
        a, b = data[va].to_numpy(), data[vb].to_numpy()
        table = pd.crosstab(data[va], data[vb]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        discordant = int(table.iloc[0, 1] + table.iloc[1, 0])
        exact = discordant < 25
        raw = 1.0 if discordant == 0 else finite_pvalue(mcnemar(table, exact=exact).pvalue)
        pvalues.append(raw)
        groups = [_info(va, a), _info(vb, b)]
        result.add_result(
            "McNemar exact" if exact else "McNemar (continuity corrected)",
            _summary(groups, binary=True),
            min(1, raw * len(pairs)),
            groups,
            alpha=p_value_threshold,
            raw_p_value=raw,
            correction_method="bonferroni",
            family_size=len(pairs),
            **_proportion_interval(a, b, p_value_threshold, len(pairs)),
        )
    omnibus = (
        pvalues[0]
        if len(pairs) == 1
        else get_cochrans_q_significance(
            data, list(data), n_resamples=n_resamples, random_state=random_state
        )
    )
    return float(omnibus), result


def _paired_t(a, b):
    d = a - b
    if np.ptp(d) == 0:
        if np.all(d == 0):
            return 1.0
        raise DegenerateDataError(
            "Constant nonzero paired differences do not estimate sampling variance."
        )
    return finite_pvalue(stats.ttest_rel(a, b).pvalue)


def get_repeated_measures_anova_significance(df, variables_to_compare):
    data = _paired(df, variables_to_compare)
    if len(data.columns) == 2:
        return _paired_t(data.iloc[:, 0].to_numpy(), data.iloc[:, 1].to_numpy())
    if np.all(np.ptp(data.to_numpy(), axis=1) == 0):
        return 1.0
    # Wide-form ANOVA assigns identity by row, independent of the original index/name.
    data.columns = [f"condition_{i}" for i in range(len(data.columns))]
    aov = rm_anova(data=data, correction=True)
    if "sphericity" in aov and not bool(aov.sphericity.iloc[0]):
        return _column(aov, "p-GG-corr", "p_GG_corr")
    return _column(aov, "p-unc", "p_unc")


def get_repeated_measures_anova_posthoc_results(df, variables_to_compare, p_value_threshold):
    validate_alpha(p_value_threshold)
    data = _paired(df, variables_to_compare)
    pairs = list(combinations(data, 2))
    result = PosthocResults()
    for va, vb in pairs:
        a, b = data[va].to_numpy(), data[vb].to_numpy()
        raw = _paired_t(a, b)
        groups = [_info(va, a), _info(vb, b)]
        result.add_result(
            "Paired t-test",
            _summary(groups),
            min(1, raw * len(pairs)),
            groups,
            alpha=p_value_threshold,
            raw_p_value=raw,
            correction_method="bonferroni",
            family_size=len(pairs),
            **_mean_interval(a, b, p_value_threshold, len(pairs), paired=True),
        )
    return result


def get_wilcoxon_results(df, variables_to_compare, p_value_threshold):
    """Test symmetry of paired differences about zero, not equality of marginal medians."""
    validate_alpha(p_value_threshold)
    data = _paired(df, variables_to_compare)
    if len(data.columns) != 2:
        raise ValueError("Exactly two variables must be compared for Wilcoxon.")
    a, b = data.iloc[:, 0].to_numpy(), data.iloc[:, 1].to_numpy()
    d = a - b
    p = 1.0 if np.all(d == 0) else finite_pvalue(stats.wilcoxon(d).pvalue)
    ranks = stats.rankdata(np.abs(d[d != 0]))
    signed = np.sign(d[d != 0])
    effect = float(np.sum(ranks * signed) / np.sum(ranks)) if len(ranks) else 0.0
    groups = [_info(data.columns[0], a), _info(data.columns[1], b)]
    result = PosthocResults()
    result.add_result(
        "Wilcoxon",
        _summary(groups, rank=True),
        p,
        groups,
        alpha=p_value_threshold,
        raw_p_value=p,
        effect_name="matched-pairs rank-biserial correlation",
        effect_size=effect,
        ci_method="Not estimated for this descriptive rank effect",
    )
    return p, result


def get_sign_results(df, variables_to_compare, p_value_threshold):
    """Exact paired sign test; zero differences excluded explicitly."""
    validate_alpha(p_value_threshold)
    data = _paired(df, variables_to_compare)
    if len(data.columns) != 2:
        raise ValueError("The sign test requires exactly two conditions.")
    a, b = data.iloc[:, 0].to_numpy(), data.iloc[:, 1].to_numpy()
    d = a - b
    nonzero = d[d != 0]
    test = (
        stats.binomtest(np.count_nonzero(nonzero > 0), len(nonzero), p=0.5)
        if len(nonzero)
        else None
    )
    p = float(test.pvalue) if test else 1.0
    interval = test.proportion_ci(confidence_level=1 - p_value_threshold) if test else None
    groups = [_info(data.columns[0], a), _info(data.columns[1], b)]
    result = PosthocResults()
    result.add_result(
        "Paired sign test",
        _summary(groups, rank=True).replace("rank comparison", "paired sign comparison"),
        p,
        groups,
        alpha=p_value_threshold,
        raw_p_value=p,
        effect_name="probability first exceeds second conditional on nonzero difference",
        effect_size=float(np.mean(nonzero > 0)) if len(nonzero) else None,
        confidence_interval=tuple(interval) if interval else None,
        confidence_level=1 - p_value_threshold if interval else None,
        ci_method="Clopper-Pearson",
        ci_scope="pointwise",
    )
    return p, result


def get_friedman_test(
    df, variables_to_compare, *, n_resamples=9999, random_state=0, permutation=None
):
    validate_options(0.05, n_resamples=n_resamples, random_state=random_state)
    data = _paired(df, variables_to_compare)
    x = data.to_numpy()
    n, k = x.shape
    if k < 3:
        raise ValueError("Friedman requires at least three conditions.")
    if np.all(np.ptp(x, axis=1) == 0):
        return 1.0, "Friedman (no within-subject variation)"
    if permutation is True or (permutation is None and (k <= 6 or n <= 10)):
        ranks = stats.rankdata(x, axis=1)

        def statistic(draws):
            return np.sum(draws.sum(axis=1) ** 2, axis=1)

        return _row_permutation_p(
            ranks, statistic, n_resamples, random_state
        ), "Friedman (within-subject permutation)"
    return finite_pvalue(stats.friedmanchisquare(*[data[c] for c in data]).pvalue), "Friedman"


def get_friedman_significance(df, variables_to_compare, **kwargs):
    return get_friedman_test(df, variables_to_compare, **kwargs)[0]


def get_nemenyi_results(df, variables_to_compare, p_value_threshold):
    validate_alpha(p_value_threshold)
    data = _paired(df, variables_to_compare)
    pairs = list(combinations(range(len(data.columns)), 2))
    result = PosthocResults()
    table = posthoc_nemenyi_friedman(data)
    ranks = stats.rankdata(data.to_numpy(), axis=1).mean(axis=0)
    for i, j in pairs:
        groups = [_info(data.columns[q], data.iloc[:, q].to_numpy()) for q in [i, j]]
        result.add_result(
            "Nemenyi",
            _summary(groups, rank=True),
            table.iloc[i, j],
            groups,
            alpha=p_value_threshold,
            correction_method="Nemenyi studentized range",
            family_size=len(pairs),
            effect_name="mean within-subject rank difference",
            effect_size=float(ranks[i] - ranks[j]),
            ci_method="Not estimated for this descriptive rank effect",
        )
    return result


def get_friedman_posthoc_results(
    df, variables_to_compare, p_value_threshold, *, n_resamples=9999, random_state=0
):
    """Pairwise within-row rank permutations with Holm adjustment, including ties."""
    validate_options(p_value_threshold, n_resamples=n_resamples, random_state=random_state)
    data = _paired(df, variables_to_compare)
    ranks = stats.rankdata(data.to_numpy(), axis=1)
    pairs = list(combinations(range(len(data.columns)), 2))
    raw = []
    for i, j in pairs:

        def statistic(draws):
            return np.abs(np.mean(draws[:, :, 0] - draws[:, :, 1], axis=1))

        pair = ranks[:, [i, j]]
        raw.append(
            1.0
            if np.all(pair[:, 0] == pair[:, 1])
            else _row_permutation_p(pair, statistic, n_resamples, random_state)
        )
    adjusted = multipletests(raw, method="holm")[1]
    result = PosthocResults()
    for (i, j), p, p_raw in zip(pairs, adjusted, raw):
        groups = [_info(data.columns[q], data.iloc[:, q].to_numpy()) for q in [i, j]]
        result.add_result(
            "Paired rank permutation",
            _summary(groups, rank=True),
            p,
            groups,
            alpha=p_value_threshold,
            raw_p_value=p_raw,
            correction_method="holm",
            family_size=len(pairs),
            effect_name="mean within-subject rank difference",
            effect_size=float(np.mean(ranks[:, i] - ranks[:, j])),
            ci_method="Not estimated for this descriptive rank effect",
        )
    return result
