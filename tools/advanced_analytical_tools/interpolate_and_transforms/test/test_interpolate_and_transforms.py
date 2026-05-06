"""Smoke tests for interpolate, diff_transform, and wavelet_transform."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import get_tool, get_tool_schema, tool_executor
from tools.advanced_analytical_tools.interpolate_and_transforms.diff_transform import (
    claude_schema as diff_transform_schema,
    diff_transform,
)
from tools.advanced_analytical_tools.interpolate_and_transforms.interpolate import (
    claude_schema as interpolate_schema,
    interpolate,
)
from tools.advanced_analytical_tools.interpolate_and_transforms.wavelet_transform import (
    claude_schema as wavelet_transform_schema,
    wavelet_transform,
)


def _assert_value_error(label: str, fn) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for {label}")


def _assert_close_list(actual: list[float | None], expected: list[float | None], tol: float = 1e-6) -> None:
    if len(actual) != len(expected):
        raise AssertionError(f"Length mismatch: {len(actual)} != {len(expected)}")
    for idx, (actual_value, expected_value) in enumerate(zip(actual, expected)):
        if actual_value is None or expected_value is None:
            if actual_value != expected_value:
                raise AssertionError(f"Mismatch at index {idx}: {actual_value!r} != {expected_value!r}")
            continue
        if not math.isclose(float(actual_value), float(expected_value), rel_tol=tol, abs_tol=tol):
            raise AssertionError(f"Mismatch at index {idx}: {actual_value!r} != {expected_value!r}")


def main() -> None:
    assert interpolate_schema["name"] == "INTERPOLATE"
    assert diff_transform_schema["name"] == "DIFF_TRANSFORM"
    assert wavelet_transform_schema["name"] == "WAVELET_TRANSFORM"
    assert interpolate_schema["input_schema"]["required"] == ["values", "method"]
    assert diff_transform_schema["input_schema"]["required"] == ["values"]
    assert "requires SciPy" in interpolate_schema["input_schema"]["properties"]["method"]["description"]

    linear_result = interpolate([1.0, np.nan, 3.0, np.nan, 5.0], method="linear")
    _assert_close_list(linear_result["values"], [1.0, 2.0, 3.0, 4.0, 5.0])
    assert linear_result["results"][0]["filled_count"] == 2
    assert linear_result["results"][0]["remaining_missing_count"] == 0

    ffill_result = interpolate([np.nan, 2.0, np.nan, np.nan, 5.0], method="ffill")
    assert ffill_result["values"][0] is None
    _assert_close_list(ffill_result["values"][1:], [2.0, 2.0, 2.0, 5.0])
    assert ffill_result["results"][0]["remaining_missing_count"] == 1

    spline_result = interpolate([0.0, 1.0, np.nan, 3.0, 4.0], method="spline")
    _assert_close_list(spline_result["values"], [0.0, 1.0, 2.0, 3.0, 4.0], tol=1e-5)
    assert spline_result["results"][0]["filled_count"] == 1

    insufficient_spline = interpolate([0.0, np.nan, 2.0, np.nan, 4.0], method="spline")
    assert insufficient_spline["results"][0]["status"] == "insufficient_data"
    assert insufficient_spline["values"][1] is None
    assert insufficient_spline["values"][3] is None

    _assert_value_error("empty interpolate input", lambda: interpolate([], method="linear"))
    _assert_value_error(
        "interpolate timestamp mismatch",
        lambda: interpolate([1.0, np.nan, 3.0], method="linear", timestamps=[0.0, 1.0]),
    )

    diff_result = diff_transform(
        [[1.0, 10.0], [3.0, np.nan], [6.0, 13.0], [10.0, 18.0]],
        timestamps=[0.0, 1.0, 2.0, 3.0],
    )
    assert diff_result["alignment"] == "right"
    assert diff_result["timestamps"] == [1.0, 2.0, 3.0]
    assert diff_result["values"] == [[2.0, None], [3.0, None], [4.0, 5.0]]
    assert diff_result["results"][0]["valid_diff_count"] == 3
    assert diff_result["results"][1]["invalid_diff_count"] == 2

    univariate_diff = diff_transform([5.0, np.nan, 9.0])
    assert univariate_diff["values"] == [None, None]
    _assert_value_error("diff length too short", lambda: diff_transform([1.0]))

    wavelet_result = wavelet_transform([1.0, 3.0, 5.0, 7.0], levels=2)
    assert wavelet_result["wavelet"] == "haar"
    _assert_close_list(wavelet_result["results"][0]["approximation_coefficients"], [8.0], tol=1e-6)
    _assert_close_list(
        wavelet_result["results"][0]["detail_coefficients"]["level_1"],
        [-math.sqrt(2.0), -math.sqrt(2.0)],
        tol=1e-6,
    )
    _assert_close_list(
        wavelet_result["results"][0]["detail_coefficients"]["level_2"],
        [-4.0],
        tol=1e-6,
    )

    odd_length_result = wavelet_transform([2.0, 4.0, 6.0], levels=2)
    assert odd_length_result["results"][0]["padded_lengths"] == {"level_1": 4, "level_2": 2}

    invalid_wavelet = wavelet_transform([[1.0, 1.0], [2.0, np.nan], [3.0, 3.0], [4.0, 4.0]], levels=1)
    assert invalid_wavelet["results"][1]["status"] == "invalid_input"
    assert "requires complete numeric input" in wavelet_transform_schema["description"]
    _assert_value_error("wavelet invalid levels", lambda: wavelet_transform([1.0, 2.0, 3.0], levels=3))

    assert get_tool("INTERPOLATE") is interpolate
    assert get_tool("diff_transform") is diff_transform
    assert get_tool_schema("WAVELET_TRANSFORM")["name"] == "WAVELET_TRANSFORM"

    registry_interp = tool_executor("INTERPOLATE", values=[1.0, np.nan, 3.0], method="linear")
    _assert_close_list(registry_interp["values"], [1.0, 2.0, 3.0])

    registry_wavelet = tool_executor("wavelet_transform", values=[1.0, 3.0, 5.0, 7.0], levels=1)
    assert registry_wavelet["results"][0]["status"] == "ok"

    print("interpolate_and_transforms smoke tests passed")


class InterpolateAndTransformSmokeTests(unittest.TestCase):
    def test_main_smoke(self) -> None:
        main()

    def test_spline_requires_scipy(self) -> None:
        with mock.patch(
            "tools.advanced_analytical_tools.interpolate_and_transforms.interpolate.CubicSpline",
            None,
        ):
            with self.assertRaises(RuntimeError):
                interpolate([0.0, 1.0, np.nan, 3.0, 4.0], method="spline")


if __name__ == "__main__":
    main()
