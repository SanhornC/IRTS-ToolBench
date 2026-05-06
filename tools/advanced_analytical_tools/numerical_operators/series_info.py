"""Retrieve shape and missingness metadata for a time series."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, to_2d_values, to_python_list


def series_info(values: list[list[float]] | np.ndarray) -> dict:
    """Return length, channel count, and missing-value summaries."""
    arr = to_2d_values(values)
    missing_mask = np.isnan(arr)
    per_channel_missing = missing_mask.sum(axis=0).astype(float)
    total_missing = int(missing_mask.sum())
    sequence_length, num_channels = arr.shape

    return {
        "sequence_length": int(sequence_length),
        "num_channels": int(num_channels),
        "channel_names": channel_labels(num_channels),
        "total_missing_count": total_missing,
        "total_missing_rate": float(total_missing / arr.size),
        "per_channel_missing_count": [int(x) for x in per_channel_missing.tolist()],
        "per_channel_missing_rate": to_python_list(per_channel_missing / sequence_length),
    }


claude_schema: dict = {
    "name": "SERIES_INFO",
    "description": "Retrieve basic metadata about a time series including length, channels, and missingness.",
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
            }
        },
        "required": ["values"],
    },
}
