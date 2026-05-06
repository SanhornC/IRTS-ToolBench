"""Run a lightweight NumPy-only Granger-style causality test."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, ensure_channel, to_2d_values, to_python_number


def _lagged_matrix(series: np.ndarray, lag: int) -> np.ndarray:
    """Build a lagged design matrix with columns [t-1, ..., t-lag]."""
    n_obs = len(series) - lag
    columns = [series[lag - step : lag - step + n_obs] for step in range(1, lag + 1)]
    return np.column_stack(columns)


def _ols_rss(design: np.ndarray, target: np.ndarray) -> float:
    """Solve least squares and return residual sum of squares."""
    beta, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    residuals = target - design @ beta
    return float(np.sum(residuals ** 2))


def granger_causality(
    values: list[list[float]] | np.ndarray,
    cause_channel: int,
    effect_channel: int,
    max_lag: int,
    decision_threshold: float = 3.0,
) -> dict:
    """Estimate whether one channel improves lagged prediction of another."""
    arr = to_2d_values(values)
    cause_idx = ensure_channel(cause_channel, arr.shape[1], "cause_channel")
    effect_idx = ensure_channel(effect_channel, arr.shape[1], "effect_channel")
    if max_lag < 1:
        raise ValueError("max_lag must be at least 1")
    if decision_threshold < 0:
        raise ValueError("decision_threshold must be non-negative")

    cause = arr[:, cause_idx]
    effect = arr[:, effect_idx]
    valid = ~np.isnan(cause) & ~np.isnan(effect)
    cause_valid = cause[valid]
    effect_valid = effect[valid]
    usable_obs = int(len(effect_valid))
    names = channel_labels(arr.shape[1])

    lag_scores = []
    valid_scores = []
    for lag in range(1, max_lag + 1):
        n_obs = usable_obs - lag
        if lag >= usable_obs or n_obs <= (1 + 2 * lag):
            lag_scores.append(
                {
                    "lag": int(lag),
                    "status": "insufficient_data",
                    "f_statistic": None,
                    "n_obs": max(n_obs, 0),
                }
            )
            continue

        target = effect_valid[lag:]
        effect_lags = _lagged_matrix(effect_valid, lag)
        cause_lags = _lagged_matrix(cause_valid, lag)
        restricted = np.column_stack([np.ones(n_obs, dtype=float), effect_lags])
        full = np.column_stack([np.ones(n_obs, dtype=float), effect_lags, cause_lags])

        restricted_rss = _ols_rss(restricted, target)
        full_rss = _ols_rss(full, target)
        improvement = max(restricted_rss - full_rss, 0.0)
        dof_full = n_obs - full.shape[1]
        denom = max(full_rss / max(dof_full, 1), 1e-12)
        f_statistic = float((improvement / lag) / denom)

        entry = {
            "lag": int(lag),
            "status": "ok",
            "f_statistic": float(f_statistic),
            "n_obs": int(n_obs),
        }
        lag_scores.append(entry)
        valid_scores.append(entry)

    if valid_scores:
        best_entry = sorted(valid_scores, key=lambda item: (-item["f_statistic"], item["lag"]))[0]
        best_lag = int(best_entry["lag"])
        best_f_statistic = float(best_entry["f_statistic"])
        granger_causes_flag = bool(best_f_statistic >= decision_threshold)
        status = "ok"
    else:
        best_lag = None
        best_f_statistic = None
        granger_causes_flag = None
        status = "insufficient_data"

    return {
        "status": status,
        "implementation": "numpy_approx",
        "cause_channel": cause_idx,
        "effect_channel": effect_idx,
        "cause_channel_name": names[cause_idx],
        "effect_channel_name": names[effect_idx],
        "max_lag": int(max_lag),
        "decision_threshold": float(decision_threshold),
        "n_obs": usable_obs,
        "best_lag": best_lag,
        "best_f_statistic": to_python_number(best_f_statistic),
        "granger_causes": granger_causes_flag,
        "lag_scores": lag_scores,
    }


claude_schema: dict = {
    "name": "GRANGER_CAUSALITY",
    "description": "Run a lightweight NumPy-only Granger-style causality test between two channels.",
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
            "cause_channel": {
                "type": "integer",
                "minimum": 0,
                "description": "Zero-based index of the candidate cause channel.",
            },
            "effect_channel": {
                "type": "integer",
                "minimum": 0,
                "description": "Zero-based index of the candidate effect channel.",
            },
            "max_lag": {
                "type": "integer",
                "minimum": 1,
                "description": "Maximum lag order to evaluate.",
            },
            "decision_threshold": {
                "type": "number",
                "minimum": 0,
                "description": "F-style score threshold used to set granger_causes. Defaults to 3.0.",
            },
        },
        "required": ["values", "cause_channel", "effect_channel", "max_lag"],
    },
}
