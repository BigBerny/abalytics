"""Reproducible examples; run after installing ABalytics."""

import numpy as np
import pandas as pd

from abalytics import analyze_dependent_groups, analyze_independent_groups
from abalytics.utils import format_results_as_table

rng = np.random.default_rng(42)
independent = pd.DataFrame(
    {
        "value": np.r_[rng.normal(10, 2, 100), rng.normal(12, 4, 100)],
        "group": ["A"] * 100 + ["B"] * 100,
    }
)
binary = pd.DataFrame(
    {
        "converted": [True] * 40 + [False] * 60 + [True] * 20 + [False] * 80,
        "group": ["A"] * 100 + ["B"] * 100,
    }
)
pre = rng.normal(50, 10, 100)
paired = pd.DataFrame({"pre": pre, "post": pre + rng.normal(3, 4, 100)})
results = [
    analyze_independent_groups(independent, "value", "group", method="mean"),
    analyze_independent_groups(binary, "converted", "group", positive_value=True),
    analyze_dependent_groups(paired, ["pre", "post"], method="mean"),
]
print(
    format_results_as_table(
        results,
        identifiers_list=[
            {"Example": name} for name in ["Independent means", "Binary conversion", "Paired means"]
        ],
        show_details=True,
    )
)
