"""Compute correlation scores across a symmetric lag range."""

from __future__ import annotations

import numpy as np

from ._common import (
    align_pair,
    channel_labels,
    ensure_channel,
    mask_valid_pairs,
    pearson_corr,
    to_2d_values,
    to_python_number,
)


def cross_correlation(
    values: list[list[float]] | np.ndarray,
    channel_1: int,
    channel_2: int,
    max_lag: int,
) -> dict:
    """Evaluate Pearson correlation over lags in [-max_lag, max_lag]."""
    arr = to_2d_values(values)
    idx1 = ensure_channel(channel_1, arr.shape[1], "channel_1")
    idx2 = ensure_channel(channel_2, arr.shape[1], "channel_2")
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative")
    if max_lag >= arr.shape[0]:
        raise ValueError("max_lag must be smaller than the sequence length")

    lag_scores = []
    valid_scores = []
    for lag in range(-max_lag, max_lag + 1):
        x_aligned, y_aligned = align_pair(arr[:, idx1], arr[:, idx2], lag)
        x_valid, y_valid = mask_valid_pairs(x_aligned, y_aligned)
        correlation = pearson_corr(x_valid, y_valid)
        entry = {
            "lag": int(lag),
            "correlation": to_python_number(correlation),
            "n_pairs": int(len(x_valid)),
        }
        lag_scores.append(entry)
        if correlation is not None:
            valid_scores.append(entry)

    names = channel_labels(arr.shape[1])
    if valid_scores:
        best_entry = sorted(
            valid_scores,
            key=lambda item: (-abs(item["correlation"]), abs(item["lag"]), item["lag"]),
        )[0]
        best_lag = int(best_entry["lag"])
        best_correlation = float(best_entry["correlation"])
        status = "ok"
    else:
        best_lag = None
        best_correlation = None
        status = "insufficient_data"

    return {
        "status": status,
        "channel_1": idx1,
        "channel_2": idx2,
        "channel_1_name": names[idx1],
        "channel_2_name": names[idx2],
        "max_lag": int(max_lag),
        "best_lag": best_lag,
        "best_correlation": to_python_number(best_correlation),
        "lag_scores": lag_scores,
    }


claude_schema: dict = {
    "name": "CROSS_CORRELATION",
    "description": "Compute Pearson correlation scores across multiple lags between two channels.",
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
            "channel_1": {
                "type": "integer",
                "minimum": 0,
                "description": "Zero-based index of the first channel.",
            },
            "channel_2": {
                "type": "integer",
                "minimum": 0,
                "description": "Zero-based index of the second channel.",
            },
            "max_lag": {
                "type": "integer",
                "minimum": 0,
                "description": "Maximum absolute lag to evaluate.",
            },
        },
        "required": ["values", "channel_1", "channel_2", "max_lag"],
    },
}
