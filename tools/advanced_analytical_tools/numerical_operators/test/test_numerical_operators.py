"""Focused tests for numerical operator tools and schemas."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.advanced_analytical_tools.numerical_operators.autocorr import autocorr
from tools.advanced_analytical_tools.numerical_operators.datapoint_value import (
    claude_schema as datapoint_value_schema,
    datapoint_value,
)
from tools.advanced_analytical_tools.numerical_operators.quantile_value import quantile_value
from tools.advanced_analytical_tools.numerical_operators.rolling_stat import rolling_stat
from tools.advanced_analytical_tools.numerical_operators.series_info import (
    claude_schema as series_info_schema,
    series_info,
)
from tools.advanced_analytical_tools.numerical_operators.summary_stats import summary_stats
from tools.advanced_analytical_tools.numerical_operators.volatility import volatility


def _values_schema_allows_null(schema: dict) -> bool:
    options = schema["input_schema"]["properties"]["values"]["items"]["anyOf"]
    has_scalar_null = any(option.get("type") == "null" for option in options)
    array_option = next(option for option in options if option.get("type") == "array")
    nested_options = array_option["items"]["anyOf"]
    has_nested_null = any(option.get("type") == "null" for option in nested_options)
    return has_scalar_null and has_nested_null


class NumericalOperatorTests(unittest.TestCase):
    def test_series_info_reports_missingness(self) -> None:
        result = series_info([[1.0, None], [np.nan, 4.0], [3.0, 6.0]])

        self.assertEqual(result["sequence_length"], 3)
        self.assertEqual(result["num_channels"], 2)
        self.assertEqual(result["total_missing_count"], 2)
        self.assertEqual(result["per_channel_missing_count"], [1, 1])
        self.assertTrue(_values_schema_allows_null(series_info_schema))

    def test_datapoint_value_by_index_and_timestamp(self) -> None:
        values = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]

        by_index = datapoint_value(values, 1.0)
        self.assertEqual(by_index["index"], 1)
        self.assertEqual(by_index["timestamp"], None)
        self.assertEqual(by_index["lookup_mode"], "index")
        self.assertEqual(by_index["values"], [2.0, 20.0])

        by_timestamp = datapoint_value(
            values,
            20.0,
            timestamps=[10.0, 20.0, 30.0],
            lookup_mode="timestamp",
        )
        self.assertEqual(by_timestamp["index"], 1)
        self.assertEqual(by_timestamp["timestamp"], 20.0)
        self.assertEqual(datapoint_value_schema["input_schema"]["required"], ["values", "index_or_timestamp"])

    def test_summary_quantile_rolling_autocorr_and_volatility(self) -> None:
        values = [[1.0, 1.0], [2.0, None], [3.0, 5.0], [4.0, 7.0]]

        summary = summary_stats(values, start=0, end=4, stat="mean")
        self.assertEqual(summary["values"], [2.5, 13.0 / 3.0])

        quantile = quantile_value(values, q=0.5)
        self.assertEqual(quantile["values"], [2.5, 5.0])

        rolling = rolling_stat(values, stat="sum", window=2, step=2)
        self.assertEqual(rolling["windows"][0]["values"], [3.0, 1.0])
        self.assertEqual(rolling["windows"][1]["values"], [7.0, 12.0])
        self.assertEqual(rolling_stat(values, stat="sum", window=2)["step"], 1)

        autocorrelation = autocorr([1.0, 2.0, 3.0, 4.0], lag=1)
        self.assertTrue(math.isclose(autocorrelation["values"][0], 1.0))

        vol = volatility([1.0, 3.0, 6.0, 10.0], window=3, step=1)
        self.assertEqual(vol["ddof"], 0)
        self.assertEqual(vol["windows"][0]["values"], [0.5])
        self.assertEqual(vol["windows"][1]["values"], [0.5])
        stepped_vol = volatility([1.0, 3.0, 6.0, 10.0], window=3, step=2)
        self.assertEqual(len(stepped_vol["windows"]), 1)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            datapoint_value([1.0, 2.0], 5)
        with self.assertRaises(ValueError):
            quantile_value([1.0, 2.0], q=1.5)
        with self.assertRaises(ValueError):
            rolling_stat([1.0, 2.0], stat="median", window=1, step=1)


if __name__ == "__main__":
    unittest.main()
