import pandas as pd
import pytest

from abalytics.analysis import AnalysisResults
from abalytics.significance_tests import GroupResult, PosthocResult
from abalytics.utils import convert_long_to_wide, format_results_as_table


class TestFormatResultsAsTable:
    def _make_result(self, significant=True):
        if significant:
            return AnalysisResults(
                significant_results=[
                    PosthocResult(
                        analysis_method="Chi-square",
                        result_pretty_text="A (80.0%) > B (40.0%)",
                        p_value=0.001,
                        groups=[
                            GroupResult(name="A", sample_size=100, mean=80.0),
                            GroupResult(name="B", sample_size=100, mean=40.0),
                        ],
                    )
                ],
                info=None,
                a_priori_test="Chi-square, p-value = 0.001",
                sample_size=200,
                dichotomous_flag=True,
            )
        return AnalysisResults(
            info="not significant (p=0.500)",
            sample_size=200,
        )

    def test_basic_output(self):
        result = self._make_result(significant=True)
        table = format_results_as_table([result])
        assert "A (80.0%) > B (40.0%)" in table
        assert "200" in table

    def test_show_only_significant_filters(self):
        results = [self._make_result(True), self._make_result(False)]
        table = format_results_as_table(results, show_only_significant_results=True)
        assert "A (80.0%) > B (40.0%)" in table
        assert "not significant" not in table

    def test_show_details(self):
        result = self._make_result(significant=True)
        table = format_results_as_table([result], show_details=True)
        assert "Chi-square" in table

    def test_identifiers(self):
        result = self._make_result(significant=True)
        table = format_results_as_table(
            [result],
            identifiers_list=[{"Test": "My Test", "Channel": "Web"}],
        )
        assert "My Test" in table
        assert "Web" in table

    def test_identifiers_length_mismatch_raises(self):
        result = self._make_result(significant=True)
        with pytest.raises(ValueError):
            format_results_as_table(
                [result, result],
                identifiers_list=[{"Test": "Only one"}],
            )

    def test_nonsignificant_shows_info(self):
        result = self._make_result(significant=False)
        table = format_results_as_table([result])
        assert "not significant" in table


class TestConvertLongToWide:
    def test_basic_conversion(self):
        df = pd.DataFrame(
            {
                "id": [1, 1, 2, 2],
                "condition": ["A", "B", "A", "B"],
                "value": [10, 20, 30, 40],
            }
        )
        wide = convert_long_to_wide(df, "id", "condition")
        assert "value_A" in wide.columns
        assert "value_B" in wide.columns
        assert len(wide) == 2

    def test_no_flatten(self):
        df = pd.DataFrame(
            {
                "id": [1, 1, 2, 2],
                "condition": ["A", "B", "A", "B"],
                "value": [10, 20, 30, 40],
            }
        )
        wide = convert_long_to_wide(df, "id", "condition", flatten_columns=False)
        # Multi-level columns should be preserved
        assert isinstance(wide.columns, pd.MultiIndex)
