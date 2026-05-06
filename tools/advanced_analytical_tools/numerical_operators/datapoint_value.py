"""Return all channel values at a specific index or timestamp."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, ensure_index, to_2d_values, to_python_list, to_timestamps


def datapoint_value(
    values: list[list[float]] | np.ndarray,
    index_or_timestamp: int | float,
    timestamps: list[float] | np.ndarray | None = None,
    lookup_mode: str = "index",
) -> dict:
    """Return channel values at an integer index or exact timestamp."""
    arr = to_2d_values(values)
    ts = to_timestamps(timestamps, arr.shape[0])

    if lookup_mode not in {"index", "timestamp"}:
        raise ValueError("lookup_mode must be either 'index' or 'timestamp'")

    if lookup_mode == "index":
        if isinstance(index_or_timestamp, bool):
            raise ValueError("index_or_timestamp must be an integer-valued index")
        numeric_index = float(index_or_timestamp)
        if not np.isfinite(numeric_index) or not numeric_index.is_integer():
            raise ValueError("index_or_timestamp must be an integer-valued index")
        idx = ensure_index(int(numeric_index), arr.shape[0])
        matched_timestamp = None if ts is None else float(ts[idx])
    else:
        if ts is None:
            raise ValueError("timestamps must be provided when lookup_mode is 'timestamp'")
        matches = np.where(ts == float(index_or_timestamp))[0]
        if len(matches) == 0:
            raise ValueError(f"timestamp {index_or_timestamp} was not found")
        idx = int(matches[0])
        matched_timestamp = float(ts[idx])

    return {
        "index": idx,
        "timestamp": matched_timestamp,
        "lookup_mode": lookup_mode,
        "channel_names": channel_labels(arr.shape[1]),
        "values": to_python_list(arr[idx]),
    }


claude_schema: dict = {
    "name": "DATAPOINT_VALUE",
    "description": "Return the values of all channels at a given index or exact timestamp.",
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
            "index_or_timestamp": {
                "type": "number",
                "description": "Integer-valued index or exact numeric timestamp to retrieve.",
            },
            "timestamps": {
                "type": ["array", "null"],
                "items": {"type": "number"},
                "description": "Optional timestamps used when retrieving by exact timestamp.",
            },
            "lookup_mode": {
                "type": "string",
                "enum": ["index", "timestamp"],
                "description": "Interpret index_or_timestamp as either an integer-valued index or an exact timestamp. Defaults to index.",
            },
        },
        "required": ["values", "index_or_timestamp"],
    },
}
