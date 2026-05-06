"""Detect per-channel spikes and dips with robust z-scores."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, to_2d_values, to_timestamps, to_python_list, to_python_number


def spike_detector(
    values: list[list[float]] | np.ndarray,
    threshold: float,
    min_sep: int,
    timestamps: list[float] | np.ndarray | None = None,
) -> dict:
    """Detect separated spikes and dips in each channel."""
    arr = to_2d_values(values)
    ts = to_timestamps(timestamps, arr.shape[0])
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if min_sep < 0:
        raise ValueError("min_sep must be non-negative")

    results = []
    for channel in range(arr.shape[1]):
        col = arr[:, channel]
        observed = col[~np.isnan(col)]
        if len(observed) < 4:
            results.append(
                {
                    "status": "insufficient_data",
                    "count": 0,
                    "indices": [],
                    "timestamps": [],
                    "kinds": [],
                    "scores": [],
                }
            )
            continue

        median = float(np.median(observed))
        deviations = np.abs(observed - median)
        mad = float(np.median(deviations))
        if mad < 1e-12:
            positive_deviations = deviations[deviations > 0]
            if len(positive_deviations) == 0:
                results.append(
                    {
                        "status": "ok",
                        "count": 0,
                        "indices": [],
                        "timestamps": [],
                        "kinds": [],
                        "scores": [],
                    }
                )
                continue

        robust_z = np.full(arr.shape[0], np.nan, dtype=float)
        valid = ~np.isnan(col)
        robust_z[valid] = (col[valid] - median) / (1.4826 * mad + 1e-9)
        candidate_indices = np.where(np.abs(robust_z) >= threshold)[0]
        ranked = sorted(candidate_indices.tolist(), key=lambda idx: abs(robust_z[idx]), reverse=True)

        kept = []
        for idx in ranked:
            if any(abs(idx - chosen_idx) < min_sep for chosen_idx in kept):
                continue
            kept.append(int(idx))

        kept.sort()
        results.append(
            {
                "status": "ok",
                "count": len(kept),
                "indices": kept,
                "timestamps": [] if ts is None else [to_python_number(float(ts[idx])) for idx in kept],
                "kinds": ["spike" if robust_z[idx] > 0 else "dip" for idx in kept],
                "scores": to_python_list(np.asarray([abs(robust_z[idx]) for idx in kept], dtype=float)),
            }
        )

    return {
        "threshold": float(threshold),
        "min_sep": int(min_sep),
        "channel_names": channel_labels(arr.shape[1]),
        "results": results,
    }


claude_schema: dict = {
    "name": "SPIKE_DETECTOR",
    "description": "Detect per-channel spikes and dips using robust z-scores and minimum separation.",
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
            "threshold": {
                "type": "number",
                "minimum": 0,
                "description": "Minimum absolute robust z-score required to keep a spike candidate.",
            },
            "min_sep": {
                "type": "integer",
                "minimum": 0,
                "description": "Minimum index separation enforced between kept detections.",
            },
            "timestamps": {
                "type": ["array", "null"],
                "items": {"type": "number"},
                "description": "Optional timestamps aligned to values for reporting detected spike times.",
            },
        },
        "required": ["values", "threshold", "min_sep"],
    },
}
