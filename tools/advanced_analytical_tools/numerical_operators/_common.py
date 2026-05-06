"""Shared helpers for numerical operator tools."""

from __future__ import annotations

from typing import Any

import numpy as np


_SUPPORTED_STATS = {"mean", "sum", "max", "min", "std"}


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
    return arr


def channel_labels(num_channels: int) -> list[str]:
    """Return stable channel labels for tool outputs."""
    return [f"channel_{idx}" for idx in range(num_channels)]


def ensure_index(index: Any, size: int) -> int:
    """Validate an integer index against the series length."""
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise ValueError("index_or_timestamp must be an integer index or numeric timestamp")
    idx = int(index)
    if idx < 0 or idx >= size:
        raise ValueError(f"index {idx} is out of bounds for series length {size}")
    return idx


def ensure_stat(stat: str) -> str:
    """Validate a supported statistic name."""
    if stat not in _SUPPORTED_STATS:
        raise ValueError(f"unsupported stat '{stat}'; expected one of {sorted(_SUPPORTED_STATS)}")
    return stat


def nan_stat(data: np.ndarray, stat: str, axis: int = 0) -> np.ndarray:
    """Compute a NaN-aware statistic along the requested axis."""
    ensure_stat(stat)
    if stat == "mean":
        return np.nanmean(data, axis=axis)
    if stat == "sum":
        return np.nansum(data, axis=axis)
    if stat == "max":
        return np.nanmax(data, axis=axis)
    if stat == "min":
        return np.nanmin(data, axis=axis)
    return np.nanstd(data, axis=axis, ddof=0)


def to_python_number(value: float) -> float | None:
    """Convert a NumPy scalar to a Python float, preserving NaN as None."""
    if value is None or np.isnan(value):
        return None
    return float(value)


def to_python_list(values: np.ndarray) -> list[float | None]:
    """Convert a numeric vector to JSON-friendly Python scalars."""
    arr = np.asarray(values, dtype=float).ravel()
    return [to_python_number(x) for x in arr]
