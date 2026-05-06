"""IRREGULARITY_SCORE irregularity operator."""

from __future__ import annotations

import numpy as np


_DEFAULT_COMPONENTS = ("gap_variance", "timestamp_cv")
_SUPPORTED_COMPONENTS = ("gap_variance", "sampling_sparsity", "timestamp_cv")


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


def irregularity_score(
    timestamps: list[float],
    components: list[str] | None = None,
    normalize: bool = True,
) -> dict:
    """Score how irregular a timestamp sequence is using simple spacing-based summaries."""
    timestamps_arr = _to_timestamps(timestamps)
    chosen_components = list(_DEFAULT_COMPONENTS) if components is None else list(components)
    if len(chosen_components) == 0:
        raise ValueError("components must be non-empty when provided")
    unknown_components = sorted(set(chosen_components) - set(_SUPPORTED_COMPONENTS))
    if unknown_components:
        raise ValueError(f"unsupported components: {unknown_components}")

    sorted_input = bool(np.all(np.diff(timestamps_arr) >= 0))
    sorted_ts = np.sort(timestamps_arr, kind="mergesort")
    if len(sorted_ts) < 2:
        component_results = {
            name: {"raw_value": 0.0, "score": 0.0}
            for name in chosen_components
        }
        return {
            "sorted_input": sorted_input,
            "normalize": bool(normalize),
            "components": component_results,
            "combined_score": 0.0,
        }

    diffs = np.diff(sorted_ts)
    mean_gap = float(np.mean(diffs))
    var_gap = float(np.var(diffs))
    cv_gap = float(np.std(diffs) / (mean_gap + 1e-9))
    span = float(sorted_ts[-1] - sorted_ts[0])
    sampling_density = float((len(sorted_ts) - 1) / span) if span > 0 else float("inf")
    sampling_sparsity = mean_gap

    component_results: dict[str, dict[str, float]] = {}
    normalized_scores: list[float] = []

    for component in chosen_components:
        if component == "gap_variance":
            raw_value = var_gap
            score = raw_value / (mean_gap**2 + 1e-9) if normalize else raw_value
        elif component == "sampling_sparsity":
            raw_value = sampling_sparsity
            score = (sampling_sparsity / (sampling_sparsity + 1.0)) if normalize else raw_value
        else:
            raw_value = cv_gap
            score = raw_value / (1.0 + raw_value) if normalize else raw_value
        component_results[component] = {
            "raw_value": float(raw_value),
            "score": float(score),
        }
        normalized_scores.append(float(score))

    combined_score = float(np.mean(normalized_scores)) if normalized_scores else 0.0
    return {
        "sorted_input": sorted_input,
        "normalize": bool(normalize),
        "components": component_results,
        "combined_score": combined_score,
        "summary": {
            "timestamp_count": int(len(sorted_ts)),
            "mean_gap": mean_gap,
            "median_gap": float(np.median(diffs)),
            "max_gap": float(np.max(diffs)),
            "sampling_density": sampling_density,
            "sampling_sparsity": sampling_sparsity,
        },
    }


claude_schema: dict = {
    "name": "IRREGULARITY_SCORE",
    "description": "Compute summary measures describing how irregular a timestamp sequence is.",
    "input_schema": {
        "type": "object",
        "properties": {
            "timestamps": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Timestamp sequence to analyze for irregular spacing.",
            },
            "components": {
                "type": ["array", "null"],
                "items": {
                    "type": "string",
                    "enum": ["gap_variance", "sampling_sparsity", "timestamp_cv"],
                },
                "description": "Optional subset of components to compute. Null computes spacing-irregularity components only; sampling_sparsity can be requested explicitly.",
            },
            "normalize": {
                "type": "boolean",
                "description": "Whether to normalize component values before combining them. Defaults to true.",
            },
        },
        "required": ["timestamps"],
    },
}
