"""Label per-channel noise as white or red from lag-1 autocorrelation."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, resolve_bounds, to_2d_values, to_timestamps, to_python_number


def noise_profile(
    values: list[list[float]] | np.ndarray,
    start: int | float | None = None,
    end: int | float | None = None,
    bound_type: str = "index",
    timestamps: list[float] | np.ndarray | None = None,
    red_threshold: float = 0.2,
) -> dict:
    """Classify the noise profile of each channel using lag-1 autocorrelation."""
    arr = to_2d_values(values)
    if red_threshold < -1 or red_threshold > 1:
        raise ValueError("red_threshold must be between -1 and 1")
    ts = to_timestamps(timestamps, arr.shape[0])
    bounds = resolve_bounds(
        arr.shape[0],
        start=start,
        end=end,
        bound_type=bound_type,
        timestamps=ts,
    )
    row_indices = bounds["indices"]

    results = []
    for channel in range(arr.shape[1]):
        segment = arr[row_indices, channel]
        if len(segment) < 2:
            results.append(
                {
                    "status": "insufficient_data",
                    "noise_type": None,
                    "lag_1_autocorr": None,
                    "n_pairs": 0,
                    "start_index": bounds["start_index"],
                    "end_index": bounds["end_index"],
                    "start_timestamp": to_python_number(bounds["start_timestamp"]),
                    "end_timestamp": to_python_number(bounds["end_timestamp"]),
                }
            )
            continue

        left = segment[:-1]
        right = segment[1:]
        valid = ~np.isnan(left) & ~np.isnan(right)
        n_pairs = int(valid.sum())
        if n_pairs < 2:
            results.append(
                {
                    "status": "insufficient_data",
                    "noise_type": None,
                    "lag_1_autocorr": None,
                    "n_pairs": n_pairs,
                    "start_index": bounds["start_index"],
                    "end_index": bounds["end_index"],
                    "start_timestamp": to_python_number(bounds["start_timestamp"]),
                    "end_timestamp": to_python_number(bounds["end_timestamp"]),
                }
            )
            continue

        x = left[valid]
        y = right[valid]
        x_centered = x - np.mean(x)
        y_centered = y - np.mean(y)
        denom = float(np.sqrt(np.sum(x_centered ** 2) * np.sum(y_centered ** 2)))
        if denom < 1e-12:
            autocorr = 0.0
        else:
            autocorr = float(np.sum(x_centered * y_centered) / denom)

        results.append(
            {
                "status": "ok",
                "noise_type": "red" if autocorr >= red_threshold else "white",
                "lag_1_autocorr": float(autocorr),
                "n_pairs": n_pairs,
                "start_index": bounds["start_index"],
                "end_index": bounds["end_index"],
                "start_timestamp": to_python_number(bounds["start_timestamp"]),
                "end_timestamp": to_python_number(bounds["end_timestamp"]),
            }
        )

    return {
        "bound_type": bound_type,
        "red_threshold": float(red_threshold),
        "channel_names": channel_labels(arr.shape[1]),
        "results": results,
    }


claude_schema: dict = {
    "name": "NOISE_PROFILE",
    "description": "Label each channel as white or red noise using lag-1 autocorrelation.",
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
            "start": {
                "type": ["integer", "number", "null"],
                "description": "Optional inclusive start bound as an index or timestamp.",
            },
            "end": {
                "type": ["integer", "number", "null"],
                "description": "Optional exclusive end bound as an index or timestamp.",
            },
            "bound_type": {
                "type": "string",
                "enum": ["index", "timestamp"],
                "description": "Interpretation of start and end bounds.",
            },
            "timestamps": {
                "type": ["array", "null"],
                "items": {"type": "number"},
                "description": "Optional timestamps aligned to values and required for timestamp bounds.",
            },
            "red_threshold": {
                "type": "number",
                "minimum": -1,
                "maximum": 1,
                "description": "Lag-1 autocorrelation threshold for classifying a channel as red noise. Defaults to 0.2.",
            },
        },
        "required": ["values"],
    },
}
