"""Detect per-channel seasonality via normalized autocorrelation."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, to_2d_values, to_python_number


def _fill_internal_nans(values: np.ndarray) -> np.ndarray:
    """Interpolate internal NaNs inside the observed span of a 1D series."""
    observed = np.where(~np.isnan(values))[0]
    first = int(observed[0])
    last = int(observed[-1])
    segment = values[first : last + 1].astype(float, copy=True)
    missing = np.isnan(segment)
    if missing.any():
        known = np.where(~missing)[0]
        segment[missing] = np.interp(np.where(missing)[0], known, segment[known])
    return segment


def seasonality_detector(values: list[list[float]] | np.ndarray, max_period: int) -> dict:
    """Estimate dominant seasonal periods for each channel."""
    arr = to_2d_values(values)
    if max_period < 2:
        raise ValueError("max_period must be at least 2")
    if max_period > arr.shape[0] // 2:
        raise ValueError("max_period must not exceed half the sequence length")

    results = []
    for channel in range(arr.shape[1]):
        col = arr[:, channel]
        valid_count = int(np.sum(~np.isnan(col)))
        if valid_count < 8:
            results.append(
                {
                    "status": "insufficient_data",
                    "detected": None,
                    "estimated_period": None,
                    "autocorr_strength": None,
                    "seasonality_strength": None,
                }
            )
            continue

        filled = _fill_internal_nans(col)
        centered = filled - np.mean(filled)
        variance = float(np.mean(centered ** 2))
        if variance < 1e-12:
            results.append(
                {
                    "status": "ok",
                    "detected": False,
                    "estimated_period": None,
                    "autocorr_strength": 0.0,
                    "seasonality_strength": "weak",
                }
            )
            continue

        max_lag = min(max_period, len(centered) // 2)
        if max_lag < 2:
            results.append(
                {
                    "status": "insufficient_data",
                    "detected": None,
                    "estimated_period": None,
                    "autocorr_strength": None,
                    "seasonality_strength": None,
                }
            )
            continue

        lag_scores = []
        for lag in range(2, max_lag + 1):
            score = float(np.mean(centered[:-lag] * centered[lag:]) / variance)
            lag_scores.append((lag, score))

        best_lag, best_score = max(lag_scores, key=lambda item: item[1])
        detected = bool(best_score >= 0.3)
        strength = "strong" if best_score >= 0.5 else "weak"
        results.append(
            {
                "status": "ok",
                "detected": detected,
                "estimated_period": int(best_lag) if detected else None,
                "autocorr_strength": to_python_number(best_score),
                "seasonality_strength": strength,
            }
        )

    return {
        "max_period": int(max_period),
        "channel_names": channel_labels(arr.shape[1]),
        "results": results,
    }


claude_schema: dict = {
    "name": "SEASONALITY_DETECTOR",
    "description": "Detect periodic patterns and estimate a dominant period per channel.",
    "input_schema": {
        "type": "object",
        "properties": {
            "values": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "number"},
                        {"type": "null"},
                        {
                            "type": "array",
                            "items": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                        },
                    ]
                },
                "description": "Time series values as shape (T,) or (T, C).",
            },
            "max_period": {
                "type": "integer",
                "minimum": 2,
                "description": "Maximum candidate period to evaluate.",
            },
        },
        "required": ["values", "max_period"],
    },
}
