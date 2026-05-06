"""Compute rolling channel-wise statistics over a sliding window."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, ensure_stat, nan_stat, to_2d_values, to_python_list


def rolling_stat(
    values: list[list[float]] | np.ndarray,
    stat: str,
    window: int,
    step: int = 1,
) -> dict:
    """Compute a channel-wise rolling statistic over sliding windows."""
    arr = to_2d_values(values)
    ensure_stat(stat)
    if window <= 0:
        raise ValueError("window must be positive")
    if step <= 0:
        raise ValueError("step must be positive")
    if window > arr.shape[0]:
        raise ValueError("window must not exceed the sequence length")

    windows = []
    for start in range(0, arr.shape[0] - window + 1, step):
        end = start + window
        stats = nan_stat(arr[start:end], stat=stat, axis=0)
        windows.append(
            {
                "start": int(start),
                "end": int(end),
                "values": to_python_list(stats),
            }
        )

    return {
        "stat": stat,
        "window": int(window),
        "step": int(step),
        "channel_names": channel_labels(arr.shape[1]),
        "windows": windows,
    }


claude_schema: dict = {
    "name": "ROLLING_STAT",
    "description": "Compute rolling channel-wise summary statistics using a sliding window.",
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
            "stat": {
                "type": "string",
                "enum": ["mean", "sum", "max", "min", "std"],
            },
            "window": {"type": "integer", "minimum": 1},
            "step": {
                "type": "integer",
                "minimum": 1,
                "description": "Number of timesteps to advance between consecutive rolling windows. Defaults to 1.",
            },
        },
        "required": ["values", "stat", "window"],
    },
}
