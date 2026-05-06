"""Compute rolling volatility from first differences."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, to_2d_values, to_python_list


def volatility(values: list[list[float]] | np.ndarray, window: int, step: int = 1) -> dict:
    """Compute rolling standard deviation of first differences per channel."""
    arr = to_2d_values(values)
    if window <= 1:
        raise ValueError("window must be greater than 1 for first-difference volatility")
    if step <= 0:
        raise ValueError("step must be positive")
    if window > arr.shape[0]:
        raise ValueError("window must not exceed the sequence length")

    windows = []
    for start in range(0, arr.shape[0] - window + 1, step):
        end = start + window
        segment = arr[start:end]
        diffs = np.diff(segment, axis=0)
        vol = np.nanstd(diffs, axis=0, ddof=0)
        windows.append(
            {
                "start": int(start),
                "end": int(end),
                "values": to_python_list(vol),
            }
        )

    return {
        "window": int(window),
        "step": int(step),
        "ddof": 0,
        "channel_names": channel_labels(arr.shape[1]),
        "windows": windows,
    }


claude_schema: dict = {
    "name": "VOLATILITY",
    "description": "Compute rolling volatility as the standard deviation of first differences.",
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
            "window": {
                "type": "integer",
                "minimum": 2,
                "description": "Window size used to compute first-difference volatility.",
            },
            "step": {
                "type": "integer",
                "minimum": 1,
                "description": "Number of timesteps to advance between rolling windows. Defaults to 1.",
            },
        },
        "required": ["values", "window"],
    },
}
