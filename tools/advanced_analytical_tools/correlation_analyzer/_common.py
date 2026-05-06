"""Shared helpers for correlation analyzer tools."""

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


def channel_labels(num_channels: int) -> list[str]:
    """Return stable channel labels for tool outputs."""
    return [f"channel_{idx}" for idx in range(num_channels)]


def ensure_channel(channel: Any, size: int, arg_name: str) -> int:
    """Validate a zero-based integer channel selector."""
    if isinstance(channel, bool) or not isinstance(channel, (int, np.integer)):
        raise ValueError(f"{arg_name} must be a zero-based integer channel index")
    idx = int(channel)
    if idx < 0 or idx >= size:
        raise ValueError(f"{arg_name}={idx} is out of bounds for {size} channels")
    return idx


def to_python_number(value: float | None) -> float | None:
    """Convert numeric output to a JSON-friendly Python scalar."""
    if value is None:
        return None
    numeric_value = float(value)
    if np.isnan(numeric_value):
        return None
    return numeric_value


def align_pair(x: np.ndarray, y: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Align two equal-length series using the documented lag convention."""
    if abs(lag) >= len(x):
        raise ValueError("absolute lag must be smaller than the sequence length")
    if lag > 0:
        return x[:-lag], y[lag:]
    if lag < 0:
        shift = -lag
        return x[shift:], y[:-shift]
    return x, y


def mask_valid_pairs(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop positions where either side of a pair is NaN."""
    valid = ~np.isnan(x) & ~np.isnan(y)
    return x[valid], y[valid]


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    """Compute Pearson correlation for two 1D vectors."""
    if len(x) < 2 or len(y) < 2:
        return None
    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)
    denom = float(np.sqrt(np.sum(x_centered ** 2) * np.sum(y_centered ** 2)))
    if denom < 1e-12:
        return None
    return float(np.sum(x_centered * y_centered) / denom)


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Assign average ranks to a 1D vector, preserving ties."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]

    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = rank
        start = end

    return ranks


def zscore(values: np.ndarray) -> np.ndarray | None:
    """Standardize a 1D vector to zero mean and unit variance."""
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=0))
    if std < 1e-12:
        return None
    return (values - mean) / std
