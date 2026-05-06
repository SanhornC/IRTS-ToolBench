"""Focused tests for correlation analyzer tools and schemas."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.advanced_analytical_tools.correlation_analyzer.channel_correlation import (
    channel_correlation,
    claude_schema as channel_correlation_schema,
)
from tools.advanced_analytical_tools.correlation_analyzer.cross_correlation import cross_correlation
from tools.advanced_analytical_tools.correlation_analyzer.dtw_distance import (
    claude_schema as dtw_distance_schema,
    dtw_distance,
)
from tools.advanced_analytical_tools.correlation_analyzer.granger_causality import granger_causality
from tools.advanced_analytical_tools.correlation_analyzer.shape_similarity import (
    claude_schema as shape_similarity_schema,
    shape_similarity,
)


def _values_schema_allows_null(schema: dict) -> bool:
    options = schema["input_schema"]["properties"]["values"]["items"]["anyOf"]
    array_option = next(option for option in options if option.get("type") == "array")
    return any(option.get("type") == "null" for option in options) and any(
        option.get("type") == "null" for option in array_option["items"]["anyOf"]
    )


class CorrelationAnalyzerTests(unittest.TestCase):
    def test_lagged_correlations_and_defaults_in_schema(self) -> None:
        values = np.column_stack(
            [
                [1.0, 2.0, 0.0, 4.0, 3.0, 8.0],
                [99.0, 1.0, 2.0, 0.0, 4.0, 3.0],
            ]
        )

        direct = channel_correlation(values, channel_1=0, channel_2=1, lag=1)
        self.assertEqual(direct["status"], "ok")
        self.assertTrue(math.isclose(direct["correlation"], 1.0))

        across_lags = cross_correlation(values, channel_1=0, channel_2=1, max_lag=2)
        self.assertEqual(across_lags["best_lag"], 1)
        self.assertTrue(math.isclose(across_lags["best_correlation"], 1.0))

        self.assertEqual(channel_correlation_schema["input_schema"]["required"], ["values", "channel_1", "channel_2"])
        self.assertTrue(_values_schema_allows_null(channel_correlation_schema))

    def test_distance_and_shape_similarity(self) -> None:
        values = np.column_stack(
            [
                [1.0, 2.0, 3.0, 4.0],
                [7.0, 9.0, 11.0, 13.0],
            ]
        )

        shape = shape_similarity(values, channel_1=0, channel_2=1)
        self.assertEqual(shape["status"], "ok")
        self.assertTrue(math.isclose(shape["similarity"], 1.0))
        self.assertEqual(shape_similarity_schema["input_schema"]["required"], ["values", "channel_1", "channel_2"])
        self.assertNotIn("norm", shape_similarity_schema["input_schema"]["properties"])

        distance = dtw_distance(np.column_stack([[1.0, 2.0, 3.0], [1.0, 2.0, 4.0]]), 0, 1)
        self.assertEqual(distance["status"], "ok")
        self.assertEqual(distance["distance_metric"], "euclidean")
        self.assertTrue(math.isclose(distance["distance"], 1.0))
        self.assertEqual(dtw_distance_schema["input_schema"]["required"], ["values", "channel_1", "channel_2"])

    def test_granger_causality_and_invalid_inputs(self) -> None:
        t = np.arange(80, dtype=float)
        cause = np.sin(t / 3.0)
        effect = np.zeros_like(cause)
        for idx in range(1, len(effect)):
            effect[idx] = 0.2 * effect[idx - 1] + 2.0 * cause[idx - 1]
        values = np.column_stack([cause, effect])

        result = granger_causality(values, cause_channel=0, effect_channel=1, max_lag=2)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["decision_threshold"], 3.0)
        self.assertTrue(result["granger_causes"])
        self.assertGreater(result["best_f_statistic"], 3.0)

        stricter = granger_causality(
            values,
            cause_channel=0,
            effect_channel=1,
            max_lag=2,
            decision_threshold=result["best_f_statistic"] + 1.0,
        )
        self.assertFalse(stricter["granger_causes"])

        with self.assertRaises(ValueError):
            channel_correlation(values, channel_1=0, channel_2=2)
        with self.assertRaises(ValueError):
            dtw_distance(values, channel_1=0, channel_2=1, distance_metric="cosine")
        with self.assertRaises(ValueError):
            granger_causality(values, cause_channel=0, effect_channel=1, max_lag=0)


if __name__ == "__main__":
    unittest.main()
