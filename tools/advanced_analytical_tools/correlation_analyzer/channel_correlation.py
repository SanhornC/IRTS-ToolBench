"""Compute lagged Pearson or Spearman correlation between two channels."""

from __future__ import annotations

import numpy as np

from ._common import (
    align_pair,
    average_ranks,
    channel_labels,
    ensure_channel,
    mask_valid_pairs,
    pearson_corr,
    to_2d_values,
    to_python_number,
)


def channel_correlation(
    values: list[list[float]] | np.ndarray,
    channel_1: int,
    channel_2: int,
    lag: int = 0,
    method: str = "pearson",
) -> dict:
    """Compute lagged correlation between two selected channels."""
    arr = to_2d_values(values)
    idx1 = ensure_channel(channel_1, arr.shape[1], "channel_1")
    idx2 = ensure_channel(channel_2, arr.shape[1], "channel_2")
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be either 'pearson' or 'spearman'")

    x_aligned, y_aligned = align_pair(arr[:, idx1], arr[:, idx2], int(lag))
    x_valid, y_valid = mask_valid_pairs(x_aligned, y_aligned)
    n_pairs = int(len(x_valid))

    if method == "spearman" and n_pairs >= 2:
        x_valid = average_ranks(x_valid)
        y_valid = average_ranks(y_valid)

    correlation = pearson_corr(x_valid, y_valid)
    names = channel_labels(arr.shape[1])
    return {
        "status": "ok" if correlation is not None else "insufficient_data",
        "channel_1": idx1,
        "channel_2": idx2,
        "channel_1_name": names[idx1],
        "channel_2_name": names[idx2],
        "lag": int(lag),
        "method": method,
        "correlation": to_python_number(correlation),
        "n_pairs": n_pairs,
    }


claude_schema: dict = {
    "name": "CHANNEL_CORRELATION",
    "description": "Compute lagged Pearson or Spearman correlation between two channels.",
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
            "lag": {
                "type": "integer",
                "description": "Optional lag where positive values compare channel_1[t] to channel_2[t + lag].",
            },
            "method": {
                "type": "string",
                "enum": ["pearson", "spearman"],
                "description": "Correlation method to compute.",
            },
        },
        "required": ["values", "channel_1", "channel_2"],
    },
}
