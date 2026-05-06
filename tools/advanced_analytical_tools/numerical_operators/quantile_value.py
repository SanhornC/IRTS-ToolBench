"""Compute channel-wise empirical quantiles."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, to_2d_values, to_python_list


def quantile_value(values: list[list[float]] | np.ndarray, q: float) -> dict:
    """Compute the empirical quantile for each channel."""
    arr = to_2d_values(values)
    if q < 0 or q > 1:
        raise ValueError("q must be between 0 and 1 inclusive")

    result = np.nanquantile(arr, q=q, axis=0)
    return {
        "q": float(q),
        "channel_names": channel_labels(arr.shape[1]),
        "values": to_python_list(result),
    }


claude_schema: dict = {
    "name": "QUANTILE_VALUE",
    "description": "Compute the empirical quantile value for each channel.",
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
            "q": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "description": "Requested quantile level.",
            },
        },
        "required": ["values", "q"],
    },
}
