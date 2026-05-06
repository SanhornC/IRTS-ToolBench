"""TIMESTAMP_JITTER_CORRECT irregularity operator."""

from __future__ import annotations

import numpy as np


def _to_timestamps(values: list[float], name: str) -> np.ndarray:
    """Validate a timestamp vector."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D numeric array-like object")
    if len(arr) == 0:
        raise ValueError(f"{name} must contain at least one timestamp")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite numeric entries")
    return arr


def timestamp_jitter_correct(
    timestamps: list[float],
    reference_cadence: float | None = None,
    anchor_timestamps: list[float] | None = None,
    correction_mode: str = "snap",
) -> dict:
    """Estimate a regular cadence and correct timestamps by snapping and/or drift removal."""
    if correction_mode not in {"snap", "drift_only", "hybrid"}:
        raise ValueError("correction_mode must be one of: snap, drift_only, hybrid")
    if reference_cadence is not None and reference_cadence <= 0:
        raise ValueError("reference_cadence must be positive when provided")

    observed_ts = _to_timestamps(timestamps, "timestamps")
    sorted_input = bool(np.all(np.diff(observed_ts) >= 0))
    order = np.argsort(observed_ts, kind="mergesort")
    sorted_ts = observed_ts[order]

    anchor_ts = None
    if anchor_timestamps is not None:
        anchor_ts = _to_timestamps(anchor_timestamps, "anchor_timestamps")
        if len(anchor_ts) != len(observed_ts):
            raise ValueError("anchor_timestamps length must match timestamps length")
        anchor_ts = anchor_ts[order]

    if len(sorted_ts) == 1:
        return {
            "correction_mode": correction_mode,
            "reference_cadence": None if reference_cadence is None else float(reference_cadence),
            "estimated_cadence": None if reference_cadence is None else float(reference_cadence),
            "estimated_total_drift": 0.0,
            "residual_total_drift": 0.0,
            "mean_abs_adjustment": 0.0,
            "max_abs_adjustment": 0.0,
            "sorted_input": sorted_input,
            "used_anchor_timestamps": anchor_ts is not None,
            "corrected_timestamps": [float(sorted_ts[0])],
        }

    cadence_source = anchor_ts if anchor_ts is not None and reference_cadence is None else sorted_ts
    positive_diffs = np.diff(cadence_source)
    cadence = float(reference_cadence) if reference_cadence is not None else float(np.median(positive_diffs))
    if cadence <= 0:
        raise ValueError("reference_cadence must resolve to a positive value")

    if anchor_ts is not None:
        estimated_total_drift = float(
            (sorted_ts[-1] - sorted_ts[0]) - (anchor_ts[-1] - anchor_ts[0])
        )
        if len(sorted_ts) >= 2 and not np.allclose(sorted_ts, sorted_ts[0]):
            slope, intercept = np.polyfit(sorted_ts, anchor_ts, 1)
            drift_corrected = slope * sorted_ts + intercept
        else:
            drift_corrected = sorted_ts + (anchor_ts[0] - sorted_ts[0])
    else:
        ideal_grid = sorted_ts[0] + cadence * np.arange(len(sorted_ts), dtype=float)
        estimated_total_drift = float(sorted_ts[-1] - ideal_grid[-1])
        drift_line = np.linspace(0.0, estimated_total_drift, len(sorted_ts))
        drift_corrected = sorted_ts - drift_line

    snap_grid = drift_corrected[0] + cadence * np.arange(len(sorted_ts), dtype=float)
    if correction_mode == "snap":
        corrected_sorted = snap_grid
    elif correction_mode == "drift_only":
        corrected_sorted = drift_corrected
    else:
        residual = drift_corrected - snap_grid
        corrected_sorted = np.where(np.abs(residual) <= 0.25 * cadence, snap_grid, drift_corrected)

    inverse_order = np.empty_like(order)
    inverse_order[order] = np.arange(len(order))
    corrected = corrected_sorted[inverse_order]

    adjustment = corrected - observed_ts
    residual_total_drift = float(corrected_sorted[-1] - corrected_sorted[0] - cadence * (len(sorted_ts) - 1))
    return {
        "correction_mode": correction_mode,
        "reference_cadence": None if reference_cadence is None else float(reference_cadence),
        "estimated_cadence": float(cadence),
        "estimated_total_drift": estimated_total_drift,
        "residual_total_drift": residual_total_drift,
        "mean_abs_adjustment": float(np.mean(np.abs(adjustment))),
        "max_abs_adjustment": float(np.max(np.abs(adjustment))),
        "sorted_input": sorted_input,
        "used_anchor_timestamps": anchor_ts is not None,
        "corrected_timestamps": corrected.astype(float).tolist(),
    }


claude_schema: dict = {
    "name": "TIMESTAMP_JITTER_CORRECT",
    "description": "Estimate and correct timestamp offsets caused by scheduling jitter or clock drift.",
    "input_schema": {
        "type": "object",
        "properties": {
            "timestamps": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Observed timestamps that may contain jitter or drift.",
            },
            "reference_cadence": {
                "type": ["number", "null"],
                "minimum": 0,
                "description": "Optional expected spacing between timestamps. Null estimates cadence from anchor intervals when anchors are provided, otherwise from observed intervals. Must be positive",
            },
            "anchor_timestamps": {
                "type": ["array", "null"],
                "items": {"type": "number"},
                "description": "Optional trusted anchors used to estimate timestamp correction offsets. When provided, length must match timestamps.",
            },
            "correction_mode": {
                "type": "string",
                "enum": ["snap", "drift_only", "hybrid"],
                "description": "Correction strategy to apply after estimating jitter or drift. Defaults to snap.",
            },
        },
        "required": ["timestamps"],
    },
}
