"""ALIGN_ASOF irregularity operator."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import Any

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


def _to_payload(values: list[float | None] | list[dict | None], expected_length: int, name: str) -> list[Any]:
    """Validate a payload vector."""
    payload = list(values)
    if len(payload) != expected_length:
        raise ValueError(f"{name} length must match its timestamp sequence")
    return payload


def _pick_match(
    left_timestamp: float,
    right_timestamps: list[float],
    direction: str,
) -> int | None:
    """Pick the best matching right-side position for one target timestamp."""
    if direction == "backward":
        pos = bisect_right(right_timestamps, left_timestamp) - 1
        return pos if pos >= 0 else None
    if direction == "forward":
        pos = bisect_left(right_timestamps, left_timestamp)
        return pos if pos < len(right_timestamps) else None

    pos = bisect_left(right_timestamps, left_timestamp)
    candidates: list[int] = []
    if pos > 0:
        candidates.append(pos - 1)
    if pos < len(right_timestamps):
        candidates.append(pos)
    if not candidates:
        return None
    return min(candidates, key=lambda idx: (abs(right_timestamps[idx] - left_timestamp), right_timestamps[idx]))


def align_asof(
    left_timestamps: list[float],
    right_timestamps: list[float],
    right_values: list[float | None] | list[dict | None],
    left_values: list[float | None] | list[dict | None] | None = None,
    direction: str = "backward",
    tolerance: float | None = None,
) -> dict:
    """Align right-side observations onto the left-side time axis with an as-of join."""
    if direction not in {"backward", "forward", "nearest"}:
        raise ValueError("direction must be one of: backward, forward, nearest")
    if tolerance is not None and tolerance < 0:
        raise ValueError("tolerance must be non-negative when provided")

    left_ts = _to_timestamps(left_timestamps, "left_timestamps")
    right_ts = _to_timestamps(right_timestamps, "right_timestamps")
    right_payload = _to_payload(right_values, len(right_ts), "right_values")
    left_payload = None if left_values is None else _to_payload(left_values, len(left_ts), "left_values")

    right_order = np.argsort(right_ts, kind="mergesort")
    right_sorted_ts = right_ts[right_order]
    right_sorted_payload = [right_payload[int(idx)] for idx in right_order.tolist()]
    right_sorted_original_idx = [int(idx) for idx in right_order.tolist()]

    aligned = []
    unmatched_left_indices: list[int] = []
    matched_right_indices: list[int] = []
    sorted_right_ts_list = right_sorted_ts.tolist()

    for left_idx, left_ts_value in enumerate(left_ts.tolist()):
        chosen_pos = _pick_match(left_ts_value, sorted_right_ts_list, direction)
        matched = chosen_pos is not None
        matched_right_index = None
        matched_right_timestamp = None
        matched_right_value = None
        signed_delta = None
        abs_delta = None

        if chosen_pos is not None:
            candidate_timestamp = float(right_sorted_ts[chosen_pos])
            delta = candidate_timestamp - float(left_ts_value)
            if tolerance is not None and abs(delta) > tolerance:
                matched = False
            else:
                matched_right_index = right_sorted_original_idx[chosen_pos]
                matched_right_timestamp = candidate_timestamp
                matched_right_value = right_sorted_payload[chosen_pos]
                signed_delta = float(delta)
                abs_delta = float(abs(delta))
                matched_right_indices.append(matched_right_index)

        if not matched:
            unmatched_left_indices.append(left_idx)

        aligned.append(
            {
                "left_index": int(left_idx),
                "left_timestamp": float(left_ts_value),
                "left_value": None if left_payload is None else left_payload[left_idx],
                "matched": matched,
                "matched_right_index": matched_right_index,
                "matched_right_timestamp": matched_right_timestamp,
                "matched_right_value": matched_right_value,
                "signed_delta": signed_delta,
                "abs_delta": abs_delta,
            }
        )

    matched_count = len(aligned) - len(unmatched_left_indices)
    unique_matched_right_indices = sorted(set(matched_right_indices))
    right_match_counts = [
        {
            "right_index": int(right_index),
            "match_count": int(matched_right_indices.count(right_index)),
        }
        for right_index in unique_matched_right_indices
    ]
    return {
        "direction": direction,
        "tolerance": None if tolerance is None else float(tolerance),
        "left_count": int(len(left_ts)),
        "right_count": int(len(right_ts)),
        "matched_count": int(matched_count),
        "unmatched_count": int(len(unmatched_left_indices)),
        "match_rate": float(matched_count / len(left_ts)),
        "unmatched_left_indices": unmatched_left_indices,
        "matched_right_indices": matched_right_indices,
        "matched_right_indices_note": (
            "As-of alignment allows many-to-one matches, so matched_right_indices can contain duplicates."
        ),
        "unique_matched_right_indices": unique_matched_right_indices,
        "right_match_counts": right_match_counts,
        "aligned": aligned,
    }


claude_schema: dict = {
    "name": "ALIGN_ASOF",
    "description": "Align observations from one irregular series onto another time axis using an as-of join.",
    "input_schema": {
        "type": "object",
        "properties": {
            "left_timestamps": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Reference timestamps that define the target alignment axis.",
            },
            "right_timestamps": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Observation timestamps to be aligned onto the target axis.",
            },
            "right_values": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "number"},
                        {"type": "object"},
                        {"type": "null"},
                    ]
                },
                "description": "Values, feature objects, or null missing values observed at right_timestamps.",
            },
            "left_values": {
                "type": ["array", "null"],
                "items": {
                    "anyOf": [
                        {"type": "number"},
                        {"type": "object"},
                        {"type": "null"},
                    ]
                },
                "description": "Optional values, feature objects, or null missing values already attached to the target axis.",
            },
            "direction": {
                "type": "string",
                "enum": ["backward", "forward", "nearest"],
                "description": "Direction used when selecting the closest eligible observation. Defaults to backward.",
            },
            "tolerance": {
                "type": ["number", "null"],
                "minimum": 0,
                "description": "Optional maximum allowable absolute time difference for a match. Null means no limit.",
            },
        },
        "required": ["left_timestamps", "right_timestamps", "right_values"],
    },
}
