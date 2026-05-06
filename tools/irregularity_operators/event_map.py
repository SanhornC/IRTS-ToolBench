"""EVENT_MAP irregularity operator."""

from __future__ import annotations

from bisect import bisect_left, bisect_right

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


def _pick_event(
    observation_timestamp: float,
    event_timestamps: list[float],
    mapping_mode: str,
) -> int | None:
    """Pick the best event position for one observation."""
    if mapping_mode == "previous":
        pos = bisect_right(event_timestamps, observation_timestamp) - 1
        return pos if pos >= 0 else None
    if mapping_mode == "next":
        pos = bisect_left(event_timestamps, observation_timestamp)
        return pos if pos < len(event_timestamps) else None

    pos = bisect_left(event_timestamps, observation_timestamp)
    candidates: list[int] = []
    if pos > 0:
        candidates.append(pos - 1)
    if pos < len(event_timestamps):
        candidates.append(pos)
    if not candidates:
        return None
    return min(candidates, key=lambda idx: (abs(event_timestamps[idx] - observation_timestamp), event_timestamps[idx]))


def event_map(
    observation_timestamps: list[float],
    event_timestamps: list[float],
    mapping_mode: str = "nearest",
    tolerance: float | None = None,
) -> dict:
    """Map observation timestamps onto event timestamps using a nearest or directional rule."""
    if mapping_mode not in {"nearest", "previous", "next"}:
        raise ValueError("mapping_mode must be one of: nearest, previous, next")
    if tolerance is not None and tolerance < 0:
        raise ValueError("tolerance must be non-negative when provided")

    observation_ts = _to_timestamps(observation_timestamps, "observation_timestamps")
    event_ts = _to_timestamps(event_timestamps, "event_timestamps")

    event_order = np.argsort(event_ts, kind="mergesort")
    event_sorted_ts = event_ts[event_order]
    event_original_indices = [int(idx) for idx in event_order.tolist()]
    event_sorted_ts_list = event_sorted_ts.tolist()

    mappings = []
    unmatched_observation_indices: list[int] = []
    matched_event_indices: list[int] = []

    for obs_idx, obs_ts_value in enumerate(observation_ts.tolist()):
        chosen_pos = _pick_event(obs_ts_value, event_sorted_ts_list, mapping_mode)
        mapped = chosen_pos is not None
        event_index = None
        event_timestamp = None
        signed_delta = None
        abs_delta = None

        if chosen_pos is not None:
            candidate_timestamp = float(event_sorted_ts[chosen_pos])
            delta = candidate_timestamp - float(obs_ts_value)
            if tolerance is not None and abs(delta) > tolerance:
                mapped = False
            else:
                event_index = event_original_indices[chosen_pos]
                event_timestamp = candidate_timestamp
                signed_delta = float(delta)
                abs_delta = float(abs(delta))
                matched_event_indices.append(event_index)

        if not mapped:
            unmatched_observation_indices.append(obs_idx)

        mappings.append(
            {
                "observation_index": int(obs_idx),
                "observation_timestamp": float(obs_ts_value),
                "mapped": mapped,
                "event_index": event_index,
                "event_timestamp": event_timestamp,
                "signed_delta": signed_delta,
                "abs_delta": abs_delta,
            }
        )

    mapped_count = len(mappings) - len(unmatched_observation_indices)
    return {
        "mapping_mode": mapping_mode,
        "tolerance": None if tolerance is None else float(tolerance),
        "observation_count": int(len(observation_ts)),
        "event_count": int(len(event_ts)),
        "mapped_count": int(mapped_count),
        "unmapped_count": int(len(unmatched_observation_indices)),
        "map_rate": float(mapped_count / len(observation_ts)),
        "unmatched_observation_indices": unmatched_observation_indices,
        "matched_event_indices": matched_event_indices,
        "mappings": mappings,
    }


claude_schema: dict = {
    "name": "EVENT_MAP",
    "description": "Map irregular observations to known event timestamps for event-driven alignment.",
    "input_schema": {
        "type": "object",
        "properties": {
            "observation_timestamps": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Timestamps of the observed measurements to be mapped.",
            },
            "event_timestamps": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Reference event timestamps used as alignment anchors.",
            },
            "mapping_mode": {
                "type": "string",
                "enum": ["nearest", "previous", "next"],
                "description": "Strategy for choosing the target event for each observation. Defaults to nearest.",
            },
            "tolerance": {
                "type": ["number", "null"],
                "minimum": 0,
                "description": "Optional maximum allowed time difference between an observation and its mapped event. Null means no limit.",
            },
        },
        "required": ["observation_timestamps", "event_timestamps"],
    },
}
