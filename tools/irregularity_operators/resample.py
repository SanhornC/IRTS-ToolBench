"""RESAMPLE irregularity operator."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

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


def _to_payload(values: list[float | None] | list[dict | None], expected_length: int) -> list[Any]:
    """Validate a payload vector."""
    payload = list(values)
    if len(payload) != expected_length:
        raise ValueError("values length must match timestamps length")
    return payload


def _aggregate_numeric(values: list[float], aggregation: str) -> float | None:
    """Aggregate numeric values with the requested reduction."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return None
    if aggregation == "mean":
        return float(np.mean(arr))
    if aggregation == "sum":
        return float(np.sum(arr))
    if aggregation == "median":
        return float(np.median(arr))
    if aggregation == "first":
        return float(arr[0])
    return float(arr[-1])


def _aggregate_payload(bucket: list[Any], aggregation: str) -> Any:
    """Aggregate one resampling bucket."""
    if len(bucket) == 0:
        return None
    non_missing_items = [item for item in bucket if item is not None]
    if not non_missing_items:
        return None
    first_item = non_missing_items[0]
    if isinstance(first_item, dict):
        if aggregation == "first":
            return deepcopy(non_missing_items[0])
        if aggregation == "last":
            return deepcopy(non_missing_items[-1])
        keys = sorted({key for item in non_missing_items if isinstance(item, dict) for key in item.keys()})
        result: dict[str, float | None] = {}
        for key in keys:
            collected = []
            for item in non_missing_items:
                if not isinstance(item, dict):
                    continue
                value = item.get(key)
                if value is None:
                    continue
                try:
                    collected.append(float(value))
                except (TypeError, ValueError):
                    continue
            result[key] = _aggregate_numeric(collected, aggregation)
        return result
    numeric_bucket = []
    for item in non_missing_items:
        try:
            numeric_bucket.append(float(item))
        except (TypeError, ValueError):
            continue
    return _aggregate_numeric(numeric_bucket, aggregation)


def _linear_between(left_value: Any, right_value: Any, weight: float) -> Any:
    """Linearly interpolate between two payload values."""
    if left_value is None or right_value is None:
        return None
    if isinstance(left_value, dict) and isinstance(right_value, dict):
        keys = sorted(set(left_value) | set(right_value))
        result: dict[str, float | None] = {}
        for key in keys:
            left_item = left_value.get(key)
            right_item = right_value.get(key)
            if left_item is None or right_item is None:
                result[key] = None
            else:
                result[key] = float((1.0 - weight) * float(left_item) + weight * float(right_item))
        return result
    return float((1.0 - weight) * float(left_value) + weight * float(right_value))


def _is_scalar_payload(values: list[Any]) -> bool:
    """Return whether the resampled payload is scalar rather than dict-valued."""
    for item in values:
        if item is None:
            continue
        return not isinstance(item, dict)
    return True


def _nearest_fill(values: list[Any], timestamps: np.ndarray) -> list[Any]:
    """Fill missing bins from the nearest known resampled value."""
    filled = list(values)
    known = [idx for idx, item in enumerate(values) if item is not None]
    if not known:
        return filled
    for idx, item in enumerate(filled):
        if item is not None:
            continue
        nearest_idx = min(known, key=lambda candidate: abs(timestamps[candidate] - timestamps[idx]))
        filled[idx] = deepcopy(values[nearest_idx])
    return filled


def _ffill(values: list[Any]) -> list[Any]:
    """Forward-fill missing bins."""
    filled = list(values)
    last_seen = None
    for idx, item in enumerate(filled):
        if item is not None:
            last_seen = deepcopy(item)
        elif last_seen is not None:
            filled[idx] = deepcopy(last_seen)
    return filled


def _linear_fill(values: list[Any], timestamps: np.ndarray) -> list[Any]:
    """Linearly interpolate empty bins between surrounding observed bins."""
    filled = list(values)
    known = [idx for idx, item in enumerate(values) if item is not None]
    if len(known) < 2:
        return filled
    for idx, item in enumerate(filled):
        if item is not None:
            continue
        left_candidates = [candidate for candidate in known if candidate < idx]
        right_candidates = [candidate for candidate in known if candidate > idx]
        if not left_candidates or not right_candidates:
            continue
        left_idx = left_candidates[-1]
        right_idx = right_candidates[0]
        weight = float((timestamps[idx] - timestamps[left_idx]) / (timestamps[right_idx] - timestamps[left_idx]))
        filled[idx] = _linear_between(values[left_idx], values[right_idx], weight)
    return filled


def resample(
    timestamps: list[float],
    values: list[float | None] | list[dict | None],
    target_interval: float,
    aggregation: str = "mean",
    interpolation: str | None = None,
) -> dict:
    """Resample irregular observations onto a regular grid using a target spacing."""
    if target_interval <= 0:
        raise ValueError("target_interval must be positive")
    if aggregation not in {"mean", "sum", "median", "first", "last"}:
        raise ValueError("aggregation must be one of: mean, sum, median, first, last")
    if interpolation not in {"linear", "nearest", "ffill", None}:
        raise ValueError("interpolation must be one of: linear, nearest, ffill, or None")

    timestamps_arr = _to_timestamps(timestamps)
    payload = _to_payload(values, len(timestamps_arr))
    order = np.argsort(timestamps_arr, kind="mergesort")
    sorted_ts = timestamps_arr[order]
    sorted_payload = [payload[int(idx)] for idx in order.tolist()]

    start = float(sorted_ts[0])
    end = float(sorted_ts[-1])
    num_bins = int(np.floor((end - start) / target_interval)) + 1
    grid = start + target_interval * np.arange(num_bins, dtype=float)

    buckets: list[list[Any]] = [[] for _ in range(num_bins)]
    bucket_counts = np.zeros(num_bins, dtype=int)
    for ts_value, item in zip(sorted_ts.tolist(), sorted_payload):
        bucket_idx = int(np.floor((ts_value - start) / target_interval + 1e-12))
        bucket_idx = min(max(bucket_idx, 0), num_bins - 1)
        buckets[bucket_idx].append(item)
        bucket_counts[bucket_idx] += 1

    resampled_values = [_aggregate_payload(bucket, aggregation) for bucket in buckets]
    observed_mask = [item is not None for item in resampled_values]
    interpolated_values = list(resampled_values)

    if interpolation == "nearest":
        interpolated_values = _nearest_fill(interpolated_values, grid)
    elif interpolation == "ffill":
        interpolated_values = _ffill(interpolated_values)
    elif interpolation == "linear":
        interpolated_values = _linear_fill(interpolated_values, grid)

    interpolation_applied = int(
        sum(
            original is None and filled is not None
            for original, filled in zip(resampled_values, interpolated_values)
        )
    )

    return {
        "target_interval": float(target_interval),
        "aggregation": aggregation,
        "interpolation": interpolation,
        "input_count": int(len(timestamps_arr)),
        "output_count": int(len(grid)),
        "timestamps": grid.tolist(),
        "values": interpolated_values,
        "observed_mask": observed_mask,
        "source_count_per_bin": bucket_counts.astype(int).tolist(),
        "interpolation_applied_count": interpolation_applied,
        "payload_type": "scalar" if _is_scalar_payload(interpolated_values) else "object",
    }


claude_schema: dict = {
    "name": "RESAMPLE",
    "description": "Resample irregular observations onto a regular grid at a requested interval.",
    "input_schema": {
        "type": "object",
        "properties": {
            "timestamps": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Irregular observation timestamps.",
            },
            "values": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "number"},
                        {"type": "object"},
                        {"type": "null"},
                    ]
                },
                "description": "Values, feature objects, or null missing values observed at the input timestamps.",
            },
            "target_interval": {
                "type": "number",
                "minimum": 0,
                "description": "Positive spacing between points on the target regular grid.",
            },
            "aggregation": {
                "type": "string",
                "enum": ["mean", "sum", "median", "first", "last"],
                "description": "Aggregation used when multiple source points map to one target bin. Defaults to mean.",
            },
            "interpolation": {
                "type": ["string", "null"],
                "enum": ["linear", "nearest", "ffill", None],
                "description": "Optional interpolation method for bins without direct observations. Null leaves empty bins unfilled.",
            },
        },
        "required": ["timestamps", "values", "target_interval"],
    },
}
