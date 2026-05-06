"""Classify per-channel trend direction over a full series or bounded interval."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, resolve_bounds, to_2d_values, to_timestamps, to_python_number


def trend_classifier(
    values: list[list[float]] | np.ndarray,
    start: int | float | None = None,
    end: int | float | None = None,
    bound_type: str = "index",
    timestamps: list[float] | np.ndarray | None = None,
) -> dict:
    """Classify linear trend direction for each channel."""
    arr = to_2d_values(values)
    ts = to_timestamps(timestamps, arr.shape[0])
    bounds = resolve_bounds(
        arr.shape[0],
        start=start,
        end=end,
        bound_type=bound_type,
        timestamps=ts,
    )
    row_indices = bounds["indices"]
    x_all = row_indices.astype(float) if bound_type == "index" else bounds["timestamps"][row_indices]

    results = []
    for channel in range(arr.shape[1]):
        y_all = arr[row_indices, channel]
        valid = ~np.isnan(y_all)
        if valid.sum() < 4:
            results.append(
                {
                    "status": "insufficient_data",
                    "direction": None,
                    "slope": None,
                    "r2": None,
                    "n_obs": int(valid.sum()),
                    "start_index": bounds["start_index"],
                    "end_index": bounds["end_index"],
                    "start_timestamp": to_python_number(bounds["start_timestamp"]),
                    "end_timestamp": to_python_number(bounds["end_timestamp"]),
                }
            )
            continue

        x = x_all[valid]
        y = y_all[valid]
        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        denom = float(np.sum((x - x_mean) ** 2))

        if denom < 1e-12:
            slope = 0.0
            r2 = 0.0
        else:
            slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
            y_hat = slope * (x - x_mean) + y_mean
            ss_res = float(np.sum((y - y_hat) ** 2))
            ss_tot = float(np.sum((y - y_mean) ** 2))
            r2 = 0.0 if ss_tot < 1e-12 else float(1 - ss_res / ss_tot)

        span = float(np.max(x) - np.min(x))
        value_range = float(np.max(y) - np.min(y))
        rel_slope = abs(slope) * span / (value_range + 1e-9)
        if rel_slope < 0.1:
            direction = "flat"
        elif slope > 0:
            direction = "up"
        else:
            direction = "down"

        results.append(
            {
                "status": "ok",
                "direction": direction,
                "slope": float(slope),
                "r2": float(r2),
                "n_obs": int(valid.sum()),
                "start_index": bounds["start_index"],
                "end_index": bounds["end_index"],
                "start_timestamp": to_python_number(bounds["start_timestamp"]),
                "end_timestamp": to_python_number(bounds["end_timestamp"]),
            }
        )

    return {
        "bound_type": bound_type,
        "channel_names": channel_labels(arr.shape[1]),
        "results": results,
    }


claude_schema: dict = {
    "name": "TREND_CLASSIFIER",
    "description": "Classify each channel trend as up, down, or flat over a full series or bounded interval.",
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
        },
        "required": ["values"],
    },
}
