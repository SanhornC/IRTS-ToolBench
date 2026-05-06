"""Measure similarity between two channels using Dynamic Time Warping."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, ensure_channel, to_2d_values, to_python_number


def _point_distance(left: float, right: float, distance_metric: str) -> float:
    """Compute the local DTW cost between two scalar samples."""
    diff = abs(left - right)
    if distance_metric == "manhattan":
        return float(diff)
    if distance_metric == "euclidean":
        return float(np.sqrt(diff ** 2))
    if distance_metric == "squared_euclidean":
        return float(diff ** 2)
    raise ValueError("distance_metric must be 'euclidean', 'manhattan', or 'squared_euclidean'")


def _dtw_path(x: np.ndarray, y: np.ndarray, distance_metric: str) -> tuple[float, int]:
    """Compute DTW distance and path length for two 1D sequences."""
    n_obs = len(x)
    m_obs = len(y)
    cost = np.full((n_obs + 1, m_obs + 1), np.inf, dtype=float)
    back = np.full((n_obs, m_obs), -1, dtype=int)
    cost[0, 0] = 0.0

    for i in range(1, n_obs + 1):
        for j in range(1, m_obs + 1):
            choices = (
                (cost[i - 1, j - 1], 0),
                (cost[i - 1, j], 1),
                (cost[i, j - 1], 2),
            )
            prev_cost, move = min(choices, key=lambda item: item[0])
            cost[i, j] = _point_distance(x[i - 1], y[j - 1], distance_metric) + prev_cost
            back[i - 1, j - 1] = move

    i = n_obs - 1
    j = m_obs - 1
    path_length = 1
    while i > 0 or j > 0:
        move = back[i, j]
        if move == 0:
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
        path_length += 1

    return float(cost[n_obs, m_obs]), int(path_length)


def dtw_distance(
    values: list[list[float]] | np.ndarray,
    channel_1: int,
    channel_2: int,
    distance_metric: str = "euclidean",
) -> dict:
    """Compute a DTW distance between two selected channels."""
    arr = to_2d_values(values)
    idx1 = ensure_channel(channel_1, arr.shape[1], "channel_1")
    idx2 = ensure_channel(channel_2, arr.shape[1], "channel_2")

    x = arr[:, idx1]
    y = arr[:, idx2]
    valid = ~np.isnan(x) & ~np.isnan(y)
    x_valid = x[valid]
    y_valid = y[valid]
    n_obs = int(len(x_valid))
    names = channel_labels(arr.shape[1])

    if n_obs == 0:
        return {
            "status": "insufficient_data",
            "channel_1": idx1,
            "channel_2": idx2,
            "channel_1_name": names[idx1],
            "channel_2_name": names[idx2],
            "distance_metric": distance_metric,
            "distance": None,
            "normalized_distance": None,
            "path_length": None,
            "n_obs": 0,
        }

    distance, path_length = _dtw_path(x_valid, y_valid, distance_metric)
    return {
        "status": "ok",
        "channel_1": idx1,
        "channel_2": idx2,
        "channel_1_name": names[idx1],
        "channel_2_name": names[idx2],
        "distance_metric": distance_metric,
        "distance": float(distance),
        "normalized_distance": to_python_number(distance / path_length),
        "path_length": int(path_length),
        "n_obs": n_obs,
    }


claude_schema: dict = {
    "name": "DTW_DISTANCE",
    "description": "Measure similarity between two channels using Dynamic Time Warping.",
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
            "channel_1": {
                "type": "integer",
                "minimum": 0,
                "description": "Zero-based index of the first channel.",
            },
            "channel_2": {
                "type": "integer",
                "minimum": 0,
                "description": "Zero-based index of the second channel.",
            },
            "distance_metric": {
                "type": "string",
                "enum": ["euclidean", "manhattan", "squared_euclidean"],
                "description": "Local distance metric used inside DTW.",
            },
        },
        "required": ["values", "channel_1", "channel_2"],
    },
}
