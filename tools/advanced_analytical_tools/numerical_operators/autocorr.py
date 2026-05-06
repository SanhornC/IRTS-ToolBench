"""Compute channel-wise autocorrelation at a specified lag."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, to_2d_values, to_python_list


def autocorr(values: list[list[float]] | np.ndarray, lag: int) -> dict:
    """Compute per-channel autocorrelation using valid overlapping pairs."""
    arr = to_2d_values(values)
    if lag <= 0 or lag >= arr.shape[0]:
        raise ValueError("lag must be positive and smaller than the sequence length")

    result = []
    for channel in range(arr.shape[1]):
        x = arr[:-lag, channel]
        y = arr[lag:, channel]
        valid = ~np.isnan(x) & ~np.isnan(y)
        if valid.sum() < 2:
            result.append(None)
            continue
        xv = x[valid]
        yv = y[valid]
        xv_centered = xv - np.mean(xv)
        yv_centered = yv - np.mean(yv)
        denom = np.sqrt(np.sum(xv_centered ** 2) * np.sum(yv_centered ** 2))
        if denom == 0:
            result.append(None)
            continue
        result.append(float(np.sum(xv_centered * yv_centered) / denom))

    return {
        "lag": int(lag),
        "channel_names": channel_labels(arr.shape[1]),
        "values": result,
    }


claude_schema: dict = {
    "name": "AUTOCORR",
    "description": "Compute the autocorrelation coefficient for each channel at a given lag.",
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
            "lag": {
                "type": "integer",
                "minimum": 1,
                "description": "Positive lag used for channel-wise autocorrelation.",
            },
        },
        "required": ["values", "lag"],
    },
}
