"""Detect per-channel change points in mean or variance."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, to_2d_values, to_python_list


def _mean_shift_score(left: np.ndarray, right: np.ndarray) -> float | None:
    """Score a mean shift using a standardized absolute difference."""
    left = left[~np.isnan(left)]
    right = right[~np.isnan(right)]
    if len(left) < 2 or len(right) < 2:
        return None
    left_mean = float(np.mean(left))
    right_mean = float(np.mean(right))
    left_var = float(np.var(left))
    right_var = float(np.var(right))
    denom = np.sqrt(left_var / len(left) + right_var / len(right)) + 1e-9
    return float(abs(right_mean - left_mean) / denom)


def _variance_shift_score(left: np.ndarray, right: np.ndarray) -> float | None:
    """Score a variance shift using the absolute log variance ratio."""
    left = left[~np.isnan(left)]
    right = right[~np.isnan(right)]
    if len(left) < 2 or len(right) < 2:
        return None
    left_var = float(np.var(left))
    right_var = float(np.var(right))
    return float(abs(np.log((right_var + 1e-9) / (left_var + 1e-9))))


def change_point_detector(
    values: list[list[float]] | np.ndarray,
    target: str = "mean",
    selection_mode: str = "top_n",
    n_change_points: int = 1,
    score_threshold: float | None = None,
) -> dict:
    """Detect structural breaks using local mean- or variance-shift scoring."""
    arr = to_2d_values(values)
    if target not in {"mean", "variance"}:
        raise ValueError("target must be either 'mean' or 'variance'")
    if selection_mode not in {"top_n", "threshold"}:
        raise ValueError("selection_mode must be either 'top_n' or 'threshold'")

    if selection_mode == "top_n":
        if isinstance(n_change_points, bool) or not isinstance(n_change_points, (int, np.integer)):
            raise ValueError("n_change_points must be a positive integer")
        selection_value = int(n_change_points)
        if selection_value < 1:
            raise ValueError("n_change_points must be at least 1")
        threshold_value = None
    else:
        if score_threshold is None:
            raise ValueError("score_threshold must be provided when selection_mode is 'threshold'")
        threshold_value = float(score_threshold)
        if threshold_value <= 0:
            raise ValueError("score_threshold must be positive")
        selection_value = threshold_value

    context = max(3, min(10, arr.shape[0] // 10))
    min_sep = context
    results = []

    for channel in range(arr.shape[1]):
        col = arr[:, channel]
        if np.sum(~np.isnan(col)) < max(6, 2 * context):
            results.append(
                {
                    "status": "insufficient_data",
                    "target": target,
                    "change_points": [],
                    "scores": [],
                    "context": int(context),
                }
            )
            continue

        candidates = []
        candidate_range = range(context, arr.shape[0] - context + 1)
        for split in candidate_range:
            left = col[split - context : split]
            right = col[split : split + context]
            if target == "mean":
                score = _mean_shift_score(left, right)
            else:
                score = _variance_shift_score(left, right)
            candidates.append((split, score))

        maxima = []
        for idx, (split, score) in enumerate(candidates):
            if score is None:
                continue
            prev_score = candidates[idx - 1][1] if idx > 0 else None
            next_score = candidates[idx + 1][1] if idx < len(candidates) - 1 else None
            if prev_score is not None and score < prev_score:
                continue
            if next_score is not None and score < next_score:
                continue
            maxima.append((split, float(score)))

        ranked = sorted(maxima, key=lambda item: item[1], reverse=True)
        kept = []
        for split, score in ranked:
            if selection_mode == "threshold" and score < selection_value:
                continue
            if any(abs(split - existing_split) < min_sep for existing_split, _ in kept):
                continue
            kept.append((split, score))
            if selection_mode == "top_n" and len(kept) >= selection_value:
                break

        kept.sort(key=lambda item: item[0])
        results.append(
            {
                "status": "ok",
                "target": target,
                "change_points": [int(split) for split, _ in kept],
                "scores": to_python_list(np.asarray([score for _, score in kept], dtype=float)),
                "context": int(context),
            }
        )

    return {
        "selection_mode": selection_mode,
        "n_change_points": int(selection_value) if selection_mode == "top_n" else None,
        "score_threshold": None if threshold_value is None else float(threshold_value),
        "selection_value": int(selection_value) if selection_mode == "top_n" else float(selection_value),
        "channel_names": channel_labels(arr.shape[1]),
        "results": results,
    }


claude_schema: dict = {
    "name": "CHANGE_POINT_DETECTOR",
    "description": "Detect structural breaks in channel mean or variance.",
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
            "target": {
                "type": "string",
                "enum": ["mean", "variance"],
                "description": "Type of structural change to detect.",
            },
            "selection_mode": {
                "type": "string",
                "enum": ["top_n", "threshold"],
                "description": "How to keep candidate change points. 'top_n' keeps the strongest n_change_points; 'threshold' keeps local maxima with score >= score_threshold.",
            },
            "n_change_points": {
                "type": "integer",
                "minimum": 1,
                "description": "Number of strongest change points to keep when selection_mode is 'top_n'. Defaults to 1.",
            },
            "score_threshold": {
                "type": ["number", "null"],
                "minimum": 0,
                "description": "Positive score threshold used when selection_mode is 'threshold'.",
            },
        },
        "required": ["values"],
    },
}
