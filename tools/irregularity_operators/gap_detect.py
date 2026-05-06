"""GAP_DETECT irregularity operator."""

from __future__ import annotations

import numpy as np


def _to_timestamps(values: list[float]) -> np.ndarray:
    """Validate a timestamp vector."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError("timestamps must be a 1D numeric array-like object")
    if len(arr) == 0:
        raise ValueError("timestamps must contain at least one timestamp")
    if not np.isfinite(arr).all():
        raise ValueError("timestamps must contain only finite numeric entries")
    return arr


def gap_detect(
    timestamps: list[float],
    gap_threshold: float | None = None,
    min_gap_length: float | None = None,
) -> dict:
    """Identify unusually large timestamp intervals and summarize the gap distribution."""
    if gap_threshold is not None and gap_threshold < 0:
        raise ValueError("gap_threshold must be non-negative when provided")
    if min_gap_length is not None and min_gap_length < 0:
        raise ValueError("min_gap_length must be non-negative when provided")

    timestamps_arr = _to_timestamps(timestamps)
    sorted_input = bool(np.all(np.diff(timestamps_arr) >= 0))
    order = np.argsort(timestamps_arr, kind="mergesort")
    sorted_ts = timestamps_arr[order]

    if len(sorted_ts) < 2:
        return {
            "sorted_input": sorted_input,
            "timestamp_count": int(len(sorted_ts)),
            "interval_count": 0,
            "gap_threshold_used": None if gap_threshold is None else float(gap_threshold),
            "typical_interval": None,
            "gap_count": 0,
            "gaps": [],
        }

    intervals = np.diff(sorted_ts)
    if not np.all(intervals >= 0):
        raise ValueError("timestamps could not be ordered into a non-decreasing sequence")

    q1 = float(np.percentile(intervals, 25))
    q3 = float(np.percentile(intervals, 75))
    iqr = q3 - q1
    threshold = float(gap_threshold) if gap_threshold is not None else float(q3 + 1.5 * iqr)
    if threshold <= 0:
        threshold = float(np.max(intervals))
    min_keep = 0.0 if min_gap_length is None else float(min_gap_length)
    typical_interval = float(np.median(intervals))

    gaps = []
    for idx, interval in enumerate(intervals.tolist()):
        interval_value = float(interval)
        if interval_value <= threshold or interval_value < min_keep:
            continue
        missing_estimate = None
        if typical_interval > 0:
            missing_estimate = max(int(round(interval_value / typical_interval)) - 1, 0)
        gaps.append(
            {
                "start_timestamp": float(sorted_ts[idx]),
                "end_timestamp": float(sorted_ts[idx + 1]),
                "gap_length": interval_value,
                "missing_interval_estimate": missing_estimate,
            }
        )

    return {
        "sorted_input": sorted_input,
        "timestamp_count": int(len(sorted_ts)),
        "interval_count": int(len(intervals)),
        "gap_threshold_used": float(threshold),
        "min_gap_length_used": float(min_keep),
        "typical_interval": typical_interval,
        "max_interval": float(np.max(intervals)),
        "mean_interval": float(np.mean(intervals)),
        "gap_count": int(len(gaps)),
        "gaps": gaps,
    }


claude_schema: dict = {
    "name": "GAP_DETECT",
    "description": "Identify gap segments in a time series and summarize their length distribution.",
    "input_schema": {
        "type": "object",
        "properties": {
            "timestamps": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Timestamp sequence to scan for large spacing gaps.",
            },
            "gap_threshold": {
                "type": ["number", "null"],
                "minimum": 0,
                "description": "Optional absolute threshold above which an interval is considered a gap. Null uses the IQR rule.",
            },
            "min_gap_length": {
                "type": ["number", "null"],
                "minimum": 0,
                "description": "Optional minimum retained gap length after detection. Null keeps every interval above the gap threshold.",
            },
        },
        "required": ["timestamps"],
    },
}
