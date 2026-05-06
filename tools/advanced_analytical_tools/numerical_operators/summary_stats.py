"""Compute channel-wise summary statistics over an index range."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, ensure_stat, nan_stat, to_2d_values, to_python_list


def summary_stats(
    values: list[list[float]] | np.ndarray,
    start: int,
    end: int,
    stat: str,
) -> dict:
    """Compute a NaN-aware channel-wise statistic over [start, end)."""
    arr = to_2d_values(values)
    ensure_stat(stat)
    if start < 0 or end < 0 or start >= end or end > arr.shape[0]:
        raise ValueError("start and end must define a non-empty valid range [start, end)")

    window = arr[start:end]
    stats = nan_stat(window, stat=stat, axis=0)
    return {
        "stat": stat,
        "start": int(start),
        "end": int(end),
        "channel_names": channel_labels(arr.shape[1]),
        "values": to_python_list(stats),
    }


claude_schema: dict = {
    "name": "SUMMARY_STATS",
    "description": "Compute a channel-wise summary statistic over an index range.",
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
            "start": {"type": "integer", "minimum": 0},
            "end": {"type": "integer", "minimum": 1},
            "stat": {
                "type": "string",
                "enum": ["mean", "sum", "max", "min", "std"],
            },
        },
        "required": ["values", "start", "end", "stat"],
    },
}
