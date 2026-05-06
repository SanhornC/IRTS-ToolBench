"""MISSING_POLICY irregularity operator."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np


_DEFAULT_STRATEGY = {
    "MCAR": "mean",
    "MAR": "forward_fill",
    "MNAR": "mask_only",
}


def _normalize_values(values: list[float | None] | list[dict | None]) -> list[Any]:
    """Normalize values to a mutable list."""
    normalized = list(values)
    if len(normalized) == 0:
        raise ValueError("values must contain at least one item")
    return normalized


def _is_observed(value: Any) -> bool:
    """Return whether one value counts as observed."""
    if value is None:
        return False
    if isinstance(value, dict):
        return any(_is_observed(item) for item in value.values())
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _forward_fill(values: list[Any], observed_mask: list[bool]) -> list[Any]:
    """Forward-fill missing entries."""
    filled = list(values)
    last_seen = None
    for idx, observed in enumerate(observed_mask):
        if observed:
            last_seen = filled[idx]
        elif last_seen is not None:
            filled[idx] = last_seen
    return filled


def _backward_fill(values: list[Any], observed_mask: list[bool]) -> list[Any]:
    """Backward-fill missing entries."""
    filled = list(values)
    next_seen = None
    for idx in range(len(filled) - 1, -1, -1):
        if observed_mask[idx]:
            next_seen = filled[idx]
        elif next_seen is not None:
            filled[idx] = next_seen
    return filled


def _mean_fill(values: list[Any], observed_mask: list[bool]) -> tuple[list[Any], float | None]:
    """Fill missing entries with the scalar or per-key mean."""
    observed_values = [values[idx] for idx, observed in enumerate(observed_mask) if observed]
    if not observed_values:
        return list(values), None
    if any(isinstance(item, dict) for item in values):
        keys = sorted({key for item in observed_values if isinstance(item, dict) for key in item.keys()})
        means: dict[str, float] = {}
        for key in keys:
            collected = []
            for item in observed_values:
                value = item.get(key)
                if value is None:
                    continue
                try:
                    collected.append(float(value))
                except (TypeError, ValueError):
                    continue
            means[key] = float(np.mean(collected)) if collected else 0.0
        filled = []
        for item, observed in zip(values, observed_mask):
            if observed:
                filled.append(item)
                continue
            if isinstance(item, dict):
                replacement = deepcopy(item)
                for key in item:
                    if not _is_observed(item.get(key)) and key in means:
                        replacement[key] = means[key]
                filled.append(replacement)
            else:
                filled.append(dict(means))
        return filled, None
    numeric = np.asarray([float(item) for item in observed_values], dtype=float)
    fill_value = float(np.mean(numeric))
    filled = [item if observed else fill_value for item, observed in zip(values, observed_mask)]
    return filled, fill_value


def _zero_fill(values: list[Any], observed_mask: list[bool], fill_value: float | None) -> tuple[list[Any], float]:
    """Fill missing entries with zero or an override constant."""
    chosen_fill = 0.0 if fill_value is None else float(fill_value)
    observed_values = [values[idx] for idx, observed in enumerate(observed_mask) if observed]
    if any(isinstance(item, dict) for item in values):
        keys = sorted({key for item in observed_values if isinstance(item, dict) for key in item.keys()})
        template = {key: chosen_fill for key in keys}
        filled = []
        for item, observed in zip(values, observed_mask):
            if observed:
                filled.append(item)
                continue
            if isinstance(item, dict):
                replacement = deepcopy(item)
                for key in item:
                    if not _is_observed(item.get(key)):
                        replacement[key] = chosen_fill
                filled.append(replacement)
            else:
                filled.append(dict(template))
        return filled, chosen_fill
    filled = [item if observed else chosen_fill for item, observed in zip(values, observed_mask)]
    return filled, chosen_fill


def missing_policy(
    values: list[float | None] | list[dict | None],
    missingness_type: str,
    observed_mask: list[bool] | None = None,
    fill_strategy: str | None = None,
    fill_value: float | None = None,
) -> dict:
    """Choose and apply a simple missing-data policy for scalar or dict payloads."""
    if missingness_type not in {"MCAR", "MAR", "MNAR"}:
        raise ValueError("missingness_type must be one of: MCAR, MAR, MNAR")

    normalized_values = _normalize_values(values)
    if observed_mask is None:
        mask = [_is_observed(item) for item in normalized_values]
    else:
        mask = [bool(item) for item in observed_mask]
        if len(mask) != len(normalized_values):
            raise ValueError("observed_mask length must match values length")

    strategy = _DEFAULT_STRATEGY[missingness_type] if fill_strategy is None else fill_strategy
    if strategy not in {"forward_fill", "backward_fill", "mean", "zero", "mask_only"}:
        raise ValueError("fill_strategy must be one of: forward_fill, backward_fill, mean, zero, mask_only")

    missing_indices = [idx for idx, observed in enumerate(mask) if not observed]
    transformed_values = list(normalized_values)
    fill_value_used = None if fill_value is None else float(fill_value)

    if strategy == "forward_fill":
        transformed_values = _forward_fill(normalized_values, mask)
    elif strategy == "backward_fill":
        transformed_values = _backward_fill(normalized_values, mask)
    elif strategy == "mean":
        transformed_values, fill_value_used = _mean_fill(normalized_values, mask)
    elif strategy == "zero":
        transformed_values, fill_value_used = _zero_fill(normalized_values, mask, fill_value)

    imputed_indices = [
        idx
        for idx in missing_indices
        if _is_observed(transformed_values[idx])
    ] if strategy != "mask_only" else []

    return {
        "missingness_type": missingness_type,
        "fill_strategy": strategy,
        "fill_value_used": fill_value_used,
        "observed_count": int(sum(mask)),
        "missing_count": int(len(mask) - sum(mask)),
        "observed_mask": mask,
        "missing_indices": missing_indices,
        "imputed_indices": imputed_indices,
        "output_values": transformed_values,
    }


claude_schema: dict = {
    "name": "MISSING_POLICY",
    "description": "Choose and apply an imputation or masking policy based on the missingness mechanism.",
    "input_schema": {
        "type": "object",
        "properties": {
            "values": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "number"},
                        {"type": "object"},
                        {"type": "null"},
                    ]
                },
                "description": "Observed values, feature objects, or null missing values before policy application.",
            },
            "missingness_type": {
                "type": "string",
                "enum": ["MCAR", "MAR", "MNAR"],
                "description": "Assumed missingness mechanism used to select a policy.",
            },
            "observed_mask": {
                "type": ["array", "null"],
                "items": {"type": "boolean"},
                "description": "Optional boolean mask indicating which positions are currently observed. Null infers the mask from values.",
            },
            "fill_strategy": {
                "type": ["string", "null"],
                "enum": ["forward_fill", "backward_fill", "mean", "zero", "mask_only", None],
                "description": "Optional strategy used if the policy imputes rather than only marks missingness. Null uses the default strategy for missingness_type.",
            },
            "fill_value": {
                "type": ["number", "null"],
                "description": "Optional scalar used when the chosen fill strategy requires a fixed value.",
            },
        },
        "required": ["values", "missingness_type"],
    },
}
