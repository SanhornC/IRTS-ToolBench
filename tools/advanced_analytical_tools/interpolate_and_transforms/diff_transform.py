"""Compute first-order differences for each channel in a time series."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, to_2d_values, to_python_values, to_timestamps


def diff_transform(
    values: list[list[float]] | np.ndarray,
    timestamps: list[float] | np.ndarray | None = None,
) -> dict:
    """Apply a first-order difference transform channel-wise."""
    arr = to_2d_values(values)
    if arr.shape[0] < 2:
        raise ValueError("values must contain at least two timesteps for differencing")

    ts = to_timestamps(timestamps, arr.shape[0])
    differences = arr[1:] - arr[:-1]
    valid_mask = ~np.isnan(arr[1:]) & ~np.isnan(arr[:-1])
    differences[~valid_mask] = np.nan

    results = []
    for channel in range(arr.shape[1]):
        channel_valid = int(np.sum(valid_mask[:, channel]))
        channel_invalid = int(valid_mask.shape[0] - channel_valid)
        results.append(
            {
                "status": "ok" if channel_valid > 0 else "insufficient_data",
                "valid_diff_count": channel_valid,
                "invalid_diff_count": channel_invalid,
            }
        )

    original_arr = np.asarray(values, dtype=float)
    return {
        "alignment": "right",
        "num_channels": int(arr.shape[1]),
        "output_length": int(differences.shape[0]),
        "channel_names": channel_labels(arr.shape[1]),
        "timestamps_provided": ts is not None,
        "timestamps": None if ts is None else ts[1:].astype(float).tolist(),
        "values": to_python_values(differences, squeeze=original_arr.ndim == 1),
        "results": results,
    }


claude_schema: dict = {
    "name": "DIFF_TRANSFORM",
    "description": "Compute first-order differences for each channel in a time series.",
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
                "description": "Time series values as shape (T,) or (T, C), with NaNs allowed.",
            },
            "timestamps": {
                "type": ["array", "null"],
                "items": {"type": "number"},
                "description": "Optional timestamps aligned to the input values.",
            },
        },
        "required": ["values"],
    },
}
