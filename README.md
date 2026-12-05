# ABalytics

Statistical comparisons for independent groups and paired/repeated conditions.
ABalytics reports the selected hypothesis, exclusions, omnibus result, **all pairwise
comparisons**, adjusted p-values, effect estimates, and confidence intervals where
supported. It does not infer randomization, independence, or business value from data.

Requires Python 3.11 or newer. Development defaults to Python 3.15.

```bash
pip install abalytics
```

## Independent groups

```python
import pandas as pd
from abalytics import analyze_independent_groups

# Each row must represent an independent experimental unit.
df = pd.read_csv("your_data.csv")
result = analyze_independent_groups(
    df,
    variable_to_analyze="order_value",
    group_column="variant",
    method="mean",          # default: Welch ANOVA + Games-Howell
    outcome_type="numeric", # prevents binary inference for a 0/1 numeric metric
)
print(result.status, result.omnibus_p_value)
for comparison in result.comparisons:
    print(comparison.groups, comparison.effect_size, comparison.confidence_interval)
```

Choose the statistical target **before inspecting significance**:

| Numeric method | Independent groups | Paired conditions |
| --- | --- | --- |
| `mean` (default) | Welch ANOVA → Games-Howell | Two: paired t-test. Three+: repeated-measures ANOVA → Bonferroni paired t-tests |
| `anova` | Equal-variance ANOVA → Tukey HSD | Not applicable; use `mean` |
| `rank` | Kruskal-Wallis → Dunn-Holm | Two: Wilcoxon. Three+: Friedman → Holm-adjusted within-subject rank permutations |
| `sign` | Not applicable | Exact sign test for two conditions; zero differences excluded |
| `auto` | Legacy normality/variance-based selection | Legacy normality-of-differences selection |

`auto` emits a warning because it can change the question from a mean comparison to
an examination of ranks. Diagnostic tests use a fixed 0.05 threshold, separate from
the requested significance threshold. Not rejecting normality or equal variances is
not proof of either assumption. Fewer than 20 observations yields a failed normality
diagnostic; this is a policy, not proof of nonnormality.

Welch does not require equal variances. It still requires a defensible sampling
approximation for group means; very heavy tails, influential outliers, and tiny
samples require separate assessment. `anova` explicitly assumes equal variances.
Rank tests are not generic substitutes for tests of means or medians.

## Binary outcomes and the positive event

```python
result = analyze_independent_groups(
    df,
    "conversion_status",
    "variant",
    outcome_type="binary",
    positive_value="converted",
)
print(result.positive_event)
```

`outcome_type="auto"` recognizes booleans, numeric 0/1, and case-insensitive string
pairs `true/false`, `yes/no`, `y/n`, and `success/failure`. Constants in these encodings
remain binary. Other encodings require `positive_value`. A numeric variable having
exactly two observed values is **not** sufficient evidence of a binary outcome.
All paired conditions must share the same encoding; unknown categories are rejected.

Independent binary outcomes use chi-square (Yates correction for 2×2 tables) when
expected counts are adequate, Fisher's exact test for sparse 2×2 tables, and conditional
Monte Carlo for sparse larger tables. Each pair is checked independently for sparse
counts and receives Bonferroni adjustment. Two-group omnibus and pairwise tests use
the same statistical method. Binary means/effects are always on the **0–1 probability
scale**, while text formats rates as percentages. Higher rates are not automatically
better: a positive event may be an error or failure if that is what you specify.

## Paired and repeated measurements

```python
from abalytics import analyze_dependent_groups

paired = pd.read_csv("paired_measurements.csv")
result = analyze_dependent_groups(
    paired,
    ["pre_score", "post_score"],
    method="mean",
    outcome_type="numeric",
)
```

Each row is one subject with correctly aligned conditions. The DataFrame index is
ignored for subject identity: named, duplicated, or nonconsecutive indexes do not
change pairing. Rows missing any selected condition are removed together and counted
in `excluded_rows`. You must assess whether complete-case analysis is appropriate.

For three or more numeric conditions, repeated-measures ANOVA uses the
Greenhouse-Geisser p-value when Mauchly's sphericity test rejects at 0.05. Pairwise
mean comparisons use paired t-tests and Bonferroni adjustment. Normality of pairwise
differences is only a diagnostic; it does not establish multivariate normality.

Wilcoxon tests a hypothesis about the symmetry of **paired differences** around zero;
it does not establish a difference between the marginal medians. If a signed-rank
hypothesis is inappropriate and the question concerns the sign of a difference,
consider the explicit `sign` method instead.

Friedman uses within-subject permutation inference for six or fewer conditions or
ten or fewer subjects; otherwise it uses the chi-square approximation. Its pairwise
comparisons permute two condition labels within each subject, using mean within-row
rank differences and Holm adjustment. This handles tied ranks. Exchangeability of
condition labels under the null must be justified by the design. The Nemenyi helper
remains available for established analyses, but is not the default posthoc method.

Paired binary data use McNemar for two conditions, and Cochran's Q followed by
Bonferroni McNemar comparisons for more conditions. McNemar is exact when there are
fewer than 25 discordant pairs. Cochran's Q uses within-subject permutations when
fewer than 25 subjects have varying responses. No discordance gives p=1.

All resampling uses `n_resamples=9999` and `random_state=0` by default. Results are
reproducible within a dependency environment, and the p-value resolution is
`1 / (n_resamples + 1)`. Resampling p-values have Monte Carlo uncertainty: increase
the count for decisions near a threshold. A seed is not a substitute for precision.

## Results and interpretation

- `status`: `significant`, `not_significant`, `omnibus_only`, `insufficient_data`, or
  `degenerate`. Invalid inputs raise `ValueError` instead of reporting nonsignificance.
- `omnibus_p_value`, `omnibus_significant`, `test_name`: structured overall result.
  `a_priori_test` remains a human-readable compatibility field, not evidence that
  the method was actually selected before seeing the data.
- `comparisons`: every pair, including nonsignificant pairs. Each has `raw_p_value`
  where available, `adjusted_p_value` (also exposed as `p_value`), `correction_method`,
  `family_size`, and `significant` (the adjusted pairwise decision).
- `significant_results`: adjusted significant pairs **only when the omnibus test also
  rejects**. An overall rejection without an identified pair has `omnibus_only` status.
  Pairwise decisions in `comparisons` are not overwritten by this presentation gate.
- `input_sample_size`, `sample_size`, `excluded_rows`: input and analyzed row counts.
  Independent sample size is total observations; paired sample size counts subjects.
- `target`, `positive_event`, `assumptions`, `notes`: the question, event definition,
  design requirements, diagnostics and any resampling/exclusion details.

Effect direction follows `groups[0]` versus `groups[1]`, never a ranking of winners:
mean and probability differences are first minus second. Dunn includes probability
of superiority (ties count half); Wilcoxon includes matched-pairs rank-biserial
correlation; Friedman posthoc reports mean within-subject rank differences. Group
medians remain descriptive and are never printed as an inferential inequality.

Mean intervals use Tukey/Games-Howell simultaneous intervals or Bonferroni paired-t
intervals. Binary difference intervals combine exact Clopper-Pearson marginal bounds
with a Bonferroni union bound; they are conservative and valid for paired as well as
independent samples under the independent-subject assumption. They need not invert
the reported binary hypothesis test. The sign test reports an exact interval for the
conditional positive-difference probability. `confidence_level` is `1 - alpha`, and
`ci_scope` identifies familywise versus pointwise coverage.

Rank-effect confidence intervals are **not estimated**; `confidence_interval` is null
and `ci_method` explains that limitation. For methods without a separate unadjusted
p-value supplied by the implementation (such as Nemenyi), `raw_p_value` is null.
Do not reinterpret a descriptive effect as a different tested estimand.

The default `min_sample_size=25` is a data policy, not a power calculation or a guarantee
of adequate cell counts. It can be lowered to at least two. The Kruskal-Wallis path
requires at least five observations per group. Infinite values, invalid alpha values,
missing columns and malformed designs are rejected. Constant numeric groups with
unestimable variance return `degenerate`; identical paired observations return p=1.

## Transforming long data

```python
from abalytics.utils import convert_long_to_wide

wide = convert_long_to_wide(
    long_data, index_col="subject_id", columns_col="condition"
)
# Only if averaging duplicate subject/condition rows is justified:
wide = convert_long_to_wide(
    long_data, "subject_id", "condition", aggregation="mean"
)
```

Duplicate subject/condition keys are rejected by default. Missing keys and flattened
column-name collisions are rejected. Use `flatten_columns=False` for multilevel
columns. Aggregation is explicit because repeated sessions are not automatically
independent observations or interchangeable repeated measurements.

## Formatting

```python
from abalytics.utils import format_results_as_table

print(format_results_as_table(
    [result], identifiers_list=[{"Experiment": "Checkout"}], show_details=True
))
```

All comparisons are shown by default. Set `show_only_significant_results=True` to
filter to omnibus-gated significant pairs. Formatting does not modify identifiers.
Small p-values are displayed as `<0.001`, not `0.000`. The unrounded values remain
available in the structured results. `output_format` accepts tabulate formats.

## Scope of inference

These functions analyze a fixed-horizon experiment. Their multiplicity corrections
cover pairs **inside one call**, not multiple metrics, segments, experiments, or
repeated monitoring of accumulating data. Prespecify the relevant testing family and
stopping rule. Sequential tests and cross-metric correction must be handled separately.

Randomization, clustering, repeated sessions per user, causal interpretation, missingness,
and practical importance cannot be inferred from dtypes. Aggregate at the randomized
unit only when justified, or use a model that explicitly handles the dependency.
Statistical significance does not establish business benefit or an important effect.

## Migration from 4.x

Version 5 changes numeric defaults to `method="mean"`. Use `method="rank"` for a
prespecified rank hypothesis, `method="anova"` for independent equal-variance ANOVA,
or explicitly request warning-bearing `method="auto"` for legacy routing. Safety,
encoding and reporting fixes still apply in legacy mode.

Binary values no longer use the majority category as success; ambiguous labels require
`positive_value`. Binary `GroupResult.mean` now consistently uses 0–1 units. Posthoc
`p_value` consistently means adjusted p-value. Tables show all comparisons by default,
and result text uses neutral comparisons instead of winner claims. Duplicate pivot
keys require an explicit aggregation rule. Python 3.11+ and Pydantic 2 are required.

## Development

With [uv](https://docs.astral.sh/uv/), create an environment using the Python version
in `.python-version` and install the latest compatible dependencies:

```bash
uv venv --seed
source .venv/bin/activate
python -m pip install --upgrade --upgrade-strategy eager -e '.[test]' build twine
```

Alternatively, create the environment with `python3.15 -m venv .venv`, activate it,
and run the same install command. On Windows, activate with `.venv\Scripts\activate`.
Repeat the install command to refresh an existing environment's dependencies.

Run the tests and build checks in the activated environment:

```bash
python -m pytest
python -m build
python -m twine check dist/*
```

Runtime dependencies use version ranges so installers can select current releases
without requiring every consumer to use the newest version. Pydantic stays within v2.
`tests/minimum-requirements.txt` pins the oldest supported runtime dependencies for
compatibility testing only; it is not the default development environment.
CI tests that minimum configuration on Python 3.11 and current compatible dependencies
on Python 3.11–3.15, builds distributions, and imports/runs the wheel in a fresh
environment outside the checkout. Release publishing uses Python 3.15 and waits for
those tests.
Local experiment scripts and data are excluded from automated test discovery.

Statistical references: [SciPy Wilcoxon](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html),
[NIST Kruskal-Wallis](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/kruskwal.htm),
[Pingouin repeated-measures ANOVA](https://pingouin-stats.org/generated/pingouin.rm_anova.html),
and [Delacre et al. on Welch and preliminary-test selection](https://doi.org/10.5334/irsp.82).
