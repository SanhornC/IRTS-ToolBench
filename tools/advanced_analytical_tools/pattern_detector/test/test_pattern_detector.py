"""Focused tests for pattern detector tools and schemas."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.advanced_analytical_tools.pattern_detector.change_point_detector import (
    change_point_detector,
    claude_schema as change_point_detector_schema,
)
from tools.advanced_analytical_tools.pattern_detector.noise_profile import (
    claude_schema as noise_profile_schema,
    noise_profile,
)
from tools.advanced_analytical_tools.pattern_detector.seasonality_detector import seasonality_detector
from tools.advanced_analytical_tools.pattern_detector.spike_detector import (
    claude_schema as spike_detector_schema,
    spike_detector,
)
from tools.advanced_analytical_tools.pattern_detector.stationarity_test import stationarity_test
from tools.advanced_analytical_tools.pattern_detector.trend_classifier import (
    claude_schema as trend_classifier_schema,
    trend_classifier,
)


def _values_schema_allows_null(schema: dict) -> bool:
    options = schema["input_schema"]["properties"]["values"]["items"]["anyOf"]
    array_option = next(option for option in options if option.get("type") == "array")
    return any(option.get("type") == "null" for option in options) and any(
        option.get("type") == "null" for option in array_option["items"]["anyOf"]
    )


class PatternDetectorTests(unittest.TestCase):
    def test_timestamp_bounds_work_for_trend_and_noise_profile(self) -> None:
        timestamps = [0.0, 1.0, 3.0, 6.0, 10.0, 15.0]
        values = [0.0, 1.0, 3.0, 6.0, 10.0, 15.0]

        trend = trend_classifier(
            values,
            start=1.0,
            end=11.0,
            bound_type="timestamp",
            timestamps=timestamps,
        )
        self.assertEqual(trend["results"][0]["status"], "ok")
        self.assertEqual(trend["results"][0]["direction"], "up")
        self.assertEqual(trend["results"][0]["start_index"], 1)
        self.assertEqual(trend["results"][0]["end_index"], 5)

        noise = noise_profile(
            values,
            start=1.0,
            end=11.0,
            bound_type="timestamp",
            timestamps=timestamps,
        )
        self.assertEqual(noise["results"][0]["status"], "ok")
        self.assertEqual(noise["results"][0]["noise_type"], "red")
        self.assertEqual(noise["red_threshold"], 0.2)

        self.assertEqual(trend_classifier_schema["input_schema"]["required"], ["values"])
        self.assertEqual(noise_profile_schema["input_schema"]["required"], ["values"])
        self.assertTrue(_values_schema_allows_null(trend_classifier_schema))

    def test_seasonality_spikes_and_change_points(self) -> None:
        seasonal_values = np.tile([0.0, 1.0, 0.0, -1.0], 12)
        seasonal = seasonality_detector(seasonal_values, max_period=8)
        self.assertTrue(seasonal["results"][0]["detected"])
        self.assertEqual(seasonal["results"][0]["estimated_period"], 4)
        self.assertGreaterEqual(seasonal["results"][0]["autocorr_strength"], 0.9)

        spiky = [0.0] * 10
        spiky[3] = 8.0
        spiky[8] = -7.0
        spikes = spike_detector(spiky, threshold=3.0, min_sep=2, timestamps=list(range(10)))
        self.assertEqual(spikes["results"][0]["indices"], [3, 8])
        self.assertEqual(spikes["results"][0]["kinds"], ["spike", "dip"])
        self.assertEqual(spike_detector_schema["input_schema"]["required"], ["values", "threshold", "min_sep"])

        shifted = [0.0] * 20 + [5.0] * 20
        changes = change_point_detector(shifted, selection_mode="top_n", n_change_points=1)
        self.assertEqual(changes["selection_mode"], "top_n")
        self.assertEqual(len(changes["results"][0]["change_points"]), 1)
        self.assertLessEqual(abs(changes["results"][0]["change_points"][0] - 20), 2)
        threshold_changes = change_point_detector(
            shifted,
            selection_mode="threshold",
            score_threshold=3.0,
        )
        self.assertEqual(threshold_changes["selection_mode"], "threshold")
        self.assertEqual(threshold_changes["score_threshold"], 3.0)
        self.assertNotIn("penalty_or_n_cp", change_point_detector_schema["input_schema"]["properties"])
        self.assertEqual(change_point_detector_schema["input_schema"]["required"], ["values"])

    def test_stationarity_and_invalid_bounds(self) -> None:
        stationary = stationarity_test(np.tile([1.0, -1.0], 20), test="kpss", critical_value=0.5)
        self.assertEqual(stationary["results"][0]["status"], "ok")
        self.assertEqual(stationary["results"][0]["stationarity"], "stationary")
        self.assertEqual(stationary["implementation"], "numpy_heuristic")
        self.assertEqual(stationary["results"][0]["critical_value"], 0.5)

        with self.assertRaises(ValueError):
            trend_classifier([1.0, 2.0, 3.0], start=0, end=None)
        with self.assertRaises(ValueError):
            noise_profile([1.0, 2.0, 3.0], bound_type="timestamp")
        with self.assertRaises(ValueError):
            seasonality_detector([1.0, 2.0, 3.0], max_period=1)


if __name__ == "__main__":
    unittest.main()
