"""Run approximate per-channel stationarity tests using NumPy only."""

from __future__ import annotations

import numpy as np

from ._common import channel_labels, to_2d_values, to_python_number


def _adf_statistic(series: np.ndarray) -> float | None:
    """Estimate a simple ADF-style t-statistic without lag augmentation."""
    y_prev = series[:-1]
    delta = np.diff(series)
    if len(delta) < 5:
        return None

    design = np.column_stack([np.ones(len(y_prev)), y_prev])
    beta, _, _, _ = np.linalg.lstsq(design, delta, rcond=None)
    residuals = delta - design @ beta
    dof = len(delta) - design.shape[1]
    if dof <= 0:
        return None

    sigma2 = float(np.sum(residuals ** 2) / dof)
    xtx_inv = np.linalg.pinv(design.T @ design)
    se = float(np.sqrt(max(sigma2 * xtx_inv[1, 1], 0.0)))
    if se < 1e-12:
        return None
    return float(beta[1] / se)


def _kpss_statistic(series: np.ndarray) -> float | None:
    """Estimate a simplified KPSS-style level-stationarity statistic."""
    n_obs = len(series)
    if n_obs < 8:
        return None

    centered = series - np.mean(series)
    variance = float(np.mean(centered ** 2))
    if variance < 1e-12:
        return 0.0

    cumulative = np.cumsum(centered)
    return float(np.sum(cumulative ** 2) / (n_obs ** 2 * (variance + 1e-9)))


def stationarity_test(
    values: list[list[float]] | np.ndarray,
    test: str,
    critical_value: float | None = None,
) -> dict:
    """Run a heuristic ADF- or KPSS-style stationarity test per channel."""
    arr = to_2d_values(values)
    if test not in {"adf", "kpss"}:
        raise ValueError("test must be either 'adf' or 'kpss'")

    resolved_critical_value = float(critical_value) if critical_value is not None else (-3.0 if test == "adf" else 0.463)
    results = []
    for channel in range(arr.shape[1]):
        observed = arr[:, channel]
        observed = observed[~np.isnan(observed)]
        n_obs = int(len(observed))
        if n_obs < 8:
            results.append(
                {
                    "status": "insufficient_data",
                    "test": test,
                    "stationarity": None,
                    "test_statistic": None,
                    "critical_value": float(resolved_critical_value),
                    "n_obs": n_obs,
                }
            )
            continue

        statistic = _adf_statistic(observed) if test == "adf" else _kpss_statistic(observed)
        if statistic is None:
            results.append(
                {
                    "status": "insufficient_data",
                    "test": test,
                    "stationarity": None,
                    "test_statistic": None,
                    "critical_value": float(resolved_critical_value),
                    "n_obs": n_obs,
                }
            )
            continue

        stationary = statistic < resolved_critical_value if test == "adf" else statistic < resolved_critical_value
        results.append(
            {
                "status": "ok",
                "test": test,
                "stationarity": "stationary" if stationary else "nonstationary",
                "test_statistic": to_python_number(statistic),
                "critical_value": float(resolved_critical_value),
                "n_obs": n_obs,
            }
        )

    return {
        "test": test,
        "implementation": "numpy_heuristic",
        "implementation_note": (
            "This is a NumPy-only heuristic, not a full statsmodels ADF/KPSS test. "
            "The critical_value is a decision threshold for this approximation."
        ),
        "channel_names": channel_labels(arr.shape[1]),
        "results": results,
    }


claude_schema: dict = {
    "name": "STATIONARITY_TEST",
    "description": (
        "Run a NumPy-only heuristic ADF- or KPSS-style stationarity check for each channel. "
        "This is not a full statistical ADF/KPSS implementation; use critical_value as an explicit decision threshold."
    ),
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
            "test": {
                "type": "string",
                "enum": ["adf", "kpss"],
                "description": "Heuristic stationarity check to run.",
            },
            "critical_value": {
                "type": ["number", "null"],
                "description": "Optional decision threshold. Defaults to -3.0 for adf and 0.463 for kpss.",
            },
        },
        "required": ["values", "test"],
    },
}
