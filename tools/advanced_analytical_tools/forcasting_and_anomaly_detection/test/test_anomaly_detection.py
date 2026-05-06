"""Lightweight tests for the DADA-backed anomaly_detection wrapper."""

from __future__ import annotations

import sys
import unittest
import importlib
from pathlib import Path
from unittest import mock

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

tool = importlib.import_module(
    "tools.advanced_analytical_tools.forcasting_and_anomaly_detection.anomaly_detection"
)


class _DummyConfig:
    seq_len = 4
    patch_len = 2


class _DummyDADAModel:
    config = _DummyConfig()

    def infer(self, batch_x, anomaly_criterion, norm, L):
        del anomaly_criterion, norm, L
        return torch.arange(batch_x.shape[1], dtype=torch.float32).unsqueeze(0)


class AnomalyDetectionTests(unittest.TestCase):
    def test_wrapper_scores_chunks_and_reports_selected_anomalies(self) -> None:
        values = np.arange(6, dtype=float)
        timestamps = np.arange(6, dtype=float) * 0.5

        with mock.patch.object(tool, "_load_model", return_value=_DummyDADAModel()):
            result = tool.anomaly_detection(values, anomaly_threshold=0.5, timestamps=timestamps)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["input_length"], 6)
        self.assertEqual(result["window_length"], 4)
        self.assertEqual(result["patch_len"], 2)
        self.assertEqual(result["selection_mode"], "top_fraction")
        self.assertEqual(result["selected_count"], 3)
        self.assertEqual(len(result["anomaly_scores"]), 6)
        self.assertEqual(len(result["anomalies"]), 3)
        self.assertTrue(all(item["timestamp"] is not None for item in result["anomalies"]))

    def test_schema_and_validation(self) -> None:
        self.assertEqual(tool.claude_schema["name"], "ANOMALY_DETECTION")
        self.assertEqual(tool.claude_schema["input_schema"]["required"], ["values", "anomaly_threshold"])
        self.assertNotIn("exclusiveMinimum", tool.claude_schema["input_schema"]["properties"]["anomaly_threshold"])
        self.assertIn("greater than 1", tool.claude_schema["input_schema"]["properties"]["anomaly_threshold"]["description"])

        with self.assertRaises(ValueError):
            tool.anomaly_detection([], anomaly_threshold=0.1)
        with self.assertRaises(ValueError):
            tool.anomaly_detection([1.0, float("nan"), 2.0], anomaly_threshold=0.1)
        with self.assertRaises(ValueError):
            tool.anomaly_detection([1.0, 2.0], anomaly_threshold=0)
        with self.assertRaises(ValueError):
            tool.anomaly_detection([1.0, 2.0], anomaly_threshold=0.1, timestamps=[1.0])


if __name__ == "__main__":
    unittest.main()
