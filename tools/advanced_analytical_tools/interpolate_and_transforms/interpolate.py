"""Impute missing values with linear, spline, or forward-fill interpolation."""

from __future__ import annotations

import numpy as np

from ._common import (
    channel_labels,
    ensure_strictly_increasing,
    to_2d_values,
    to_python_values,
    to_timestamps,
)

try:
    from scipy.interpolate import CubicSpline
except ImportError:  # pragma: no cover - exercised only when SciPy is missing
    CubicSpline = None


def _forward_fill(series: np.ndarray) -> tuple[np.ndarray, int]:
    """Forward-fill one series, preserving leading NaNs."""
    filled = series.copy()
    observed = ~np.isnan(series)
    if not observed.any():
        return filled, 0

    filled_count = 0
    last_seen = np.nan
    for idx, value in enumerate(filled):
        if np.isnan(value):
            if not np.isnan(last_seen):
                filled[idx] = last_seen
                filled_count += 1
        else:
            last_seen = float(value)
    return filled, filled_count


def _linear_fill(series: np.ndarray, axis_values: np.ndarray) -> tuple[np.ndarray, int]:
    """Fill interior missing spans by piecewise linear interpolation."""
    filled = series.copy()
    observed = ~np.isnan(series)
    if observed.sum() < 2:
        return filled, 0

    observed_indices = np.flatnonzero(observed)
    first_idx = int(observed_indices[0])
    last_idx = int(observed_indices[-1])
    all_indices = np.arange(len(series), dtype=int)
    interior_missing = (~observed) & (all_indices > first_idx) & (all_indices < last_idx)
    if not interior_missing.any():
        return filled, 0

    filled[interior_missing] = np.interp(
        axis_values[interior_missing],
        axis_values[observed],
        series[observed],
    )
    return filled, int(interior_missing.sum())


def _spline_fill(series: np.ndarray, axis_values: np.ndarray) -> tuple[np.ndarray, int]:
    """Fill interior missing spans by natural cubic spline interpolation."""
    if CubicSpline is None:
        raise RuntimeError(
            "INTERPOLATE with method='spline' requires SciPy in the active interpreter"
        )

    filled = series.copy()
    observed = ~np.isnan(series)
    if observed.sum() < 4:
        return filled, 0

    spline = CubicSpline(
        axis_values[observed],
        series[observed],
        bc_type="natural",
        extrapolate=False,
    )
    candidate_indices = np.flatnonzero(~observed)
    if len(candidate_indices) == 0:
        return filled, 0

    candidate_values = spline(axis_values[candidate_indices])
    valid_fill = ~np.isnan(candidate_values)
    if valid_fill.any():
        filled[candidate_indices[valid_fill]] = candidate_values[valid_fill]
    return filled, int(valid_fill.sum())


def interpolate(
    values: list[list[float]] | np.ndarray,
    method: str,
    timestamps: list[float] | np.ndarray | None = None,
) -> dict:
    """Impute missing values channel-wise across the full series."""
    arr = to_2d_values(values)
    ts = to_timestamps(timestamps, arr.shape[0])
    axis_values = (
        np.arange(arr.shape[0], dtype=float)
        if ts is None
        else ensure_strictly_increasing(ts.astype(float), "timestamps")
    )

    if method not in {"linear", "spline", "ffill"}:
        raise ValueError("method must be one of: linear, spline, ffill")

    transformed = arr.copy()
    results = []
    for channel in range(arr.shape[1]):
        series = arr[:, channel]
        observed_count = int(np.sum(~np.isnan(series)))
        missing_before = int(np.sum(np.isnan(series)))

        if method == "ffill":
            filled_series, filled_count = _forward_fill(series)
            status = "ok" if observed_count > 0 or missing_before == 0 else "insufficient_data"
        elif method == "linear":
            filled_series, filled_count = _linear_fill(series, axis_values)
            status = "ok" if observed_count >= 2 or missing_before == 0 else "insufficient_data"
        else:
            filled_series, filled_count = _spline_fill(series, axis_values)
            status = "ok" if observed_count >= 4 or missing_before == 0 else "insufficient_data"

        transformed[:, channel] = filled_series
        results.append(
            {
                "status": status,
                "observed_count": observed_count,
                "missing_count_before": missing_before,
                "filled_count": int(filled_count),
                "remaining_missing_count": int(np.sum(np.isnan(filled_series))),
            }
        )

    original_arr = np.asarray(values, dtype=float)
    return {
        "method": method,
        "num_channels": int(arr.shape[1]),
        "channel_names": channel_labels(arr.shape[1]),
        "timestamps_provided": ts is not None,
        "timestamps": None if ts is None else ts.astype(float).tolist(),
        "values": to_python_values(transformed, squeeze=original_arr.ndim == 1),
        "results": results,
    }


claude_schema: dict = {
    "name": "INTERPOLATE",
    "description": (
        "Impute missing values channel-wise with linear interpolation, natural cubic spline "
        "interpolation, or forward-fill."
    ),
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
                "description": "Time series values as shape (T,) or (T, C), with NaNs allowed.",
            },
            "method": {
                "type": "string",
                "enum": ["linear", "spline", "ffill"],
                "description": "Interpolation method used independently for each channel. method='spline' requires SciPy.",
            },
            "timestamps": {
                "type": ["array", "null"],
                "items": {"type": "number"},
                "description": (
                    "Optional strictly increasing timestamps aligned to the input values. "
                    "Used as the interpolation axis when provided."
                ),
            },
        },
        "required": ["values", "method"],
    },
}
