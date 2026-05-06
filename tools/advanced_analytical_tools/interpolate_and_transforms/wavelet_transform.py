"""Compute a NumPy-only multilevel Haar wavelet decomposition."""

from __future__ import annotations

import math

import numpy as np

from ._common import channel_labels, to_2d_values, to_python_vector


_HAAR_SCALE = math.sqrt(2.0)


def _max_levels(length: int) -> int:
    """Return the maximum supported level count for the input length."""
    if length < 2:
        return 0
    return int(math.ceil(math.log2(length)))


def _haar_decompose(series: np.ndarray, levels: int) -> tuple[np.ndarray, list[np.ndarray], dict[str, int]]:
    """Perform a multilevel Haar decomposition with edge padding for odd lengths."""
    current = np.asarray(series, dtype=float)
    details: list[np.ndarray] = []
    padded_lengths: dict[str, int] = {}

    for level in range(1, levels + 1):
        if len(current) % 2 == 1:
            current = np.concatenate([current, current[-1:]])
        padded_lengths[f"level_{level}"] = int(len(current))

        even = current[0::2]
        odd = current[1::2]
        approximation = (even + odd) / _HAAR_SCALE
        detail = (even - odd) / _HAAR_SCALE

        details.append(detail)
        current = approximation

    return current, details, padded_lengths


def wavelet_transform(
    values: list[list[float]] | np.ndarray,
    levels: int,
) -> dict:
    """Decompose each channel with a multilevel Haar wavelet transform."""
    arr = to_2d_values(values)
    if isinstance(levels, bool) or not isinstance(levels, (int, np.integer)):
        raise ValueError("levels must be an integer")

    chosen_levels = int(levels)
    max_supported_levels = _max_levels(arr.shape[0])
    if chosen_levels < 1 or chosen_levels > max_supported_levels:
        raise ValueError(
            f"levels must be between 1 and {max_supported_levels} for input length {arr.shape[0]}"
        )

    results = []
    for channel in range(arr.shape[1]):
        series = arr[:, channel]
        if np.isnan(series).any():
            results.append(
                {
                    "status": "invalid_input",
                    "original_length": int(len(series)),
                    "approximation_coefficients": None,
                    "detail_coefficients": None,
                    "padded_lengths": None,
                }
            )
            continue

        approximation, details, padded_lengths = _haar_decompose(series, chosen_levels)
        results.append(
            {
                "status": "ok",
                "original_length": int(len(series)),
                "approximation_coefficients": to_python_vector(approximation),
                "detail_coefficients": {
                    f"level_{idx}": to_python_vector(detail)
                    for idx, detail in enumerate(details, start=1)
                },
                "padded_lengths": padded_lengths,
            }
        )

    return {
        "wavelet": "haar",
        "levels": chosen_levels,
        "num_channels": int(arr.shape[1]),
        "channel_names": channel_labels(arr.shape[1]),
        "results": results,
    }


claude_schema: dict = {
    "name": "WAVELET_TRANSFORM",
    "description": (
        "Compute a multilevel NumPy-only Haar wavelet decomposition for each channel. "
        "Unlike NaN-tolerant tools, this transform requires complete numeric input; channels with NaN are marked invalid_input."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "values": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "number"},
                        {"type": "array", "items": {"type": "number"}},
                    ]
                },
                "description": "Time series values as shape (T,) or (T, C). Null/NaN values are not accepted for wavelet decomposition.",
            },
            "levels": {
                "type": "integer",
                "minimum": 1,
                "description": "Number of Haar decomposition levels to compute.",
            },
        },
        "required": ["values", "levels"],
    },
}
