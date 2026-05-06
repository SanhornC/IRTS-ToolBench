"""Compute shape similarity between two channels using z-score normalization."""

from __future__ import annotations

import numpy as np

from ._common import (
    channel_labels,
    ensure_channel,
    mask_valid_pairs,
    pearson_corr,
    to_2d_values,
    to_python_number,
    zscore,
)


def shape_similarity(
    values: list[list[float]] | np.ndarray,
    channel_1: int,
    channel_2: int,
    norm: str = "zscore",
) -> dict:
    """Compute amplitude-invariant shape similarity between two channels."""
    arr = to_2d_values(values)
    idx1 = ensure_channel(channel_1, arr.shape[1], "channel_1")
    idx2 = ensure_channel(channel_2, arr.shape[1], "channel_2")
    if norm != "zscore":
        raise ValueError("norm must be 'zscore' for this implementation")

    x_valid, y_valid = mask_valid_pairs(arr[:, idx1], arr[:, idx2])
    n_pairs = int(len(x_valid))
    names = channel_labels(arr.shape[1])
    if n_pairs < 2:
        return {
            "status": "insufficient_data",
            "channel_1": idx1,
            "channel_2": idx2,
            "channel_1_name": names[idx1],
            "channel_2_name": names[idx2],
            "norm": norm,
            "similarity": None,
            "n_pairs": n_pairs,
        }

    x_scaled = zscore(x_valid)
    y_scaled = zscore(y_valid)
    similarity = None if x_scaled is None or y_scaled is None else pearson_corr(x_scaled, y_scaled)

    return {
        "status": "ok" if similarity is not None else "insufficient_data",
        "channel_1": idx1,
        "channel_2": idx2,
        "channel_1_name": names[idx1],
        "channel_2_name": names[idx2],
        "norm": norm,
        "similarity": to_python_number(similarity),
        "n_pairs": n_pairs,
    }


claude_schema: dict = {
    "name": "SHAPE_SIMILARITY",
    "description": "Measure amplitude-invariant shape similarity between two channels using z-score normalization.",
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
        },
        "required": ["values", "channel_1", "channel_2"],
    },
}
