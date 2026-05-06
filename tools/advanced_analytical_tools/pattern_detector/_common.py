"""Shared helpers for pattern detector tools."""

from __future__ import annotations

from typing import Any

import numpy as np


def to_2d_values(values: list[list[float]] | np.ndarray) -> np.ndarray:
    """Normalize array-like values to a float ndarray of shape (T, C)."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("values must be a 1D or 2D numeric array-like object")
    if arr.shape[0] == 0:
        raise ValueError("values must contain at least one timestep")
    return arr


def to_timestamps(
    timestamps: list[float] | np.ndarray | None,
    expected_length: int,
) -> np.ndarray | None:
    """Normalize optional timestamps to a 1D float ndarray."""
    if timestamps is None:
        return None
    arr = np.asarray(timestamps, dtype=float)
    if arr.ndim != 1:
        raise ValueError("timestamps must be a 1D numeric array-like object")
    if len(arr) != expected_length:
        raise ValueError("timestamps length must match the number of timesteps in values")
    if np.isnan(arr).any():
        raise ValueError("timestamps must not contain NaN values")
    return arr


def channel_labels(num_channels: int) -> list[str]:
    """Return stable channel labels for tool outputs."""
    return [f"channel_{idx}" for idx in range(num_channels)]


def to_python_number(value: float | None) -> float | None:
    """Convert a NumPy scalar to a Python float, preserving NaN as None."""
    if value is None:
        return None
    numeric_value = float(value)
    if np.isnan(numeric_value):
        return None
    return numeric_value


def to_python_list(values: np.ndarray | list[float]) -> list[float | None]:
    """Convert a numeric vector to JSON-friendly Python scalars."""
    arr = np.asarray(values, dtype=float).ravel()
    return [to_python_number(x) for x in arr]


def resolve_bounds(
    length: int,
    start: int | float | None = None,
    end: int | float | None = None,
    bound_type: str = "index",
    timestamps: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Resolve optional index or timestamp bounds into selected row indices."""
    ts = to_timestamps(timestamps, length)

    if bound_type not in {"index", "timestamp"}:
        raise ValueError("bound_type must be either 'index' or 'timestamp'")

    if (start is None) != (end is None):
        raise ValueError("start and end must either both be provided or both be omitted")

    if bound_type == "timestamp" and ts is None:
        raise ValueError("timestamps must be provided when bound_type is 'timestamp'")

    if start is None and end is None:
        indices = np.arange(length, dtype=int)
    elif bound_type == "index":
        if isinstance(start, bool) or isinstance(end, bool):
            raise ValueError("start and end index bounds must be integers")
        if not isinstance(start, (int, np.integer)) or not isinstance(end, (int, np.integer)):
            raise ValueError("start and end index bounds must be integers")
        start_idx = int(start)
        end_idx = int(end)
        if start_idx < 0 or end_idx < 0 or start_idx >= end_idx or end_idx > length:
            raise ValueError("start and end must define a non-empty valid range [start, end)")
        indices = np.arange(start_idx, end_idx, dtype=int)
    elif start is not None and end is not None and ts is not None:
        start_value = float(start)
        end_value = float(end)
        if start_value >= end_value:
            raise ValueError("start and end must define a non-empty valid range [start, end)")
        indices = np.where((ts >= start_value) & (ts < end_value))[0]
        if len(indices) == 0:
            raise ValueError("timestamp bounds did not select any rows")

    start_index = int(indices[0])
    end_index = int(indices[-1] + 1)
    return {
        "indices": indices,
        "start_index": start_index,
        "end_index": end_index,
        "start_timestamp": None if ts is None else float(ts[indices[0]]),
        "end_timestamp": None if ts is None else float(ts[indices[-1]]),
        "timestamps": ts,
    }
