"""Lightweight tests for the LightGTS-backed forecaster wrapper."""

from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

tool = importlib.import_module(
    "tools.advanced_analytical_tools.forcasting_and_anomaly_detection.forcasting"
)


class _DummyLightGTS:
    def generate(self, inputs, patch_len, stride_len, max_output_length, inference_patch_len):
        del patch_len, stride_len, inference_patch_len
        channels = inputs.shape[2]
        output = torch.zeros((1, max_output_length, channels), dtype=torch.float32)
        output[0, :, :] = inputs[0, -1, :]
        return output


class ForecasterTests(unittest.TestCase):
    def test_forecaster_wrapper_uses_model_output_shape(self) -> None:
        values = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])

        with mock.patch.object(tool, "_load_model", return_value=_DummyLightGTS()):
            result = tool.forecaster(
                values,
                forecast_horizon=3,
                patch_len=2,
            )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["forecast_horizon"], 3)
        self.assertEqual(result["input_length"], 4)
        self.assertEqual(result["num_channels"], 2)
        self.assertEqual(result["forecast"], [[4.0, 40.0], [4.0, 40.0], [4.0, 40.0]])

    def test_schema_and_validation(self) -> None:
        self.assertEqual(tool.claude_schema["name"], "FORECASTER")
        self.assertEqual(tool.claude_schema["input_schema"]["required"], ["values", "forecast_horizon"])
        self.assertNotIn("stride_len", tool.claude_schema["input_schema"]["properties"])
        self.assertNotIn("inference_patch_len", tool.claude_schema["input_schema"]["properties"])

        with self.assertRaises(ValueError):
            tool.forecaster([1.0, 2.0], forecast_horizon=0, patch_len=1)
        with self.assertRaises(ValueError):
            tool.forecaster([1.0, 2.0, 3.0], forecast_horizon=1, patch_len=2)
        with self.assertRaises(ValueError):
            tool.forecaster([1.0, 2.0], forecast_horizon=1, patch_len=1, stride_len=2, inference_patch_len=1)
        with self.assertRaises(ValueError):
            tool.forecaster([1.0, float("nan")], forecast_horizon=1, patch_len=1)


if __name__ == "__main__":
    unittest.main()
