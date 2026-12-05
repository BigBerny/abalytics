from . import significance_tests, utils
from .analysis import AnalysisResults, analyze_dependent_groups, analyze_independent_groups

__version__ = "5.0.0"

__all__ = [
    "AnalysisResults",
    "analyze_dependent_groups",
    "analyze_independent_groups",
    "significance_tests",
    "utils",
]
