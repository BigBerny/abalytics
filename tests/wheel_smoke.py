"""Run against an installed wheel from outside the repository, without pytest."""

import importlib.metadata
import pathlib

import numpy as np
import pandas as pd

import abalytics

assert "site-packages" in str(pathlib.Path(abalytics.__file__))
assert importlib.metadata.version("abalytics") == abalytics.__version__
rng = np.random.default_rng(4)
x = pd.DataFrame(
    {"value": np.r_[rng.normal(0, 1, 50), rng.normal(2, 3, 50)], "group": [1] * 50 + [2] * 50}
)
a = abalytics.analyze_independent_groups(x, "value", "group")
assert a.test_name == "Welch's ANOVA" and len(a.comparisons) == 1
paired = pd.DataFrame(rng.normal(size=(50, 3)), columns=["value", "index", "third"]).rename_axis(
    "participant"
)
b = abalytics.analyze_dependent_groups(paired, list(paired))
assert b.omnibus_p_value is not None
c = abalytics.analyze_dependent_groups(paired, list(paired), method="rank", n_resamples=99)
assert len(c.comparisons) == 3
binary = pd.DataFrame({"pre": ["no"] * 40 + ["yes"] * 10, "post": ["no"] * 10 + ["yes"] * 40})
assert abalytics.analyze_dependent_groups(binary, list(binary)).significant_results
print("Installed-wheel smoke tests passed.")
