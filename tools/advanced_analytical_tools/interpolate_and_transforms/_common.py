"""Shared helpers for interpolation and transform tools."""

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
    if arr.shape[1] == 0:
        raise ValueError("values must contain at least one channel")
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


def ensure_strictly_increasing(axis_values: np.ndarray, name: str) -> np.ndarray:
    """Validate that axis values are strictly increasing."""
    if np.any(np.diff(axis_values) <= 0):
        raise ValueError(f"{name} must be strictly increasing")
    return axis_values


def channel_labels(num_channels: int) -> list[str]:
    """Return stable channel labels for tool outputs."""
    return [f"channel_{idx}" for idx in range(num_channels)]


def to_python_number(value: float | None) -> float | None:
    """Convert a numeric scalar to JSON-friendly Python form."""
    if value is None:
        return None
    numeric_value = float(value)
    if np.isnan(numeric_value):
        return None
    return numeric_value


def to_python_vector(values: np.ndarray | list[float]) -> list[float | None]:
    """Convert a numeric vector to JSON-friendly Python scalars."""
    arr = np.asarray(values, dtype=float).ravel()
    return [to_python_number(item) for item in arr]


def to_python_matrix(values: np.ndarray) -> list[list[float | None]]:
    """Convert a numeric matrix to JSON-friendly Python scalars."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError("values must be a 2D numeric array")
    return [to_python_vector(row) for row in arr]


def to_python_values(values: np.ndarray, squeeze: bool = False) -> list[Any]:
    """Convert normalized values back into a JSON-friendly series or matrix."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError("values must be a 2D numeric array")
    if squeeze and arr.shape[1] == 1:
        return to_python_vector(arr[:, 0])
    return to_python_matrix(arr)
