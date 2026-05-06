"""Convenience imports for the public tool callables."""

from __future__ import annotations

from typing import Any, Callable

from .advanced_analytical_tools import *
from .irregularity_operators import *


tools = [
    channel_correlation_schema,
    cross_correlation_schema,
    dtw_distance_schema,
    granger_causality_schema,
    shape_similarity_schema,
    anomaly_detection_schema,
    forecaster_schema,
    autocorr_schema,
    datapoint_value_schema,
    diff_transform_schema,
    interpolate_schema,
    quantile_value_schema,
    rolling_stat_schema,
    series_info_schema,
    summary_stats_schema,
    volatility_schema,
    wavelet_transform_schema,
    change_point_detector_schema,
    noise_profile_schema,
    seasonality_detector_schema,
    spike_detector_schema,
    stationarity_test_schema,
    trend_classifier_schema,
    align_asof_schema,
    event_map_schema,
    gap_detect_schema,
    irregularity_score_schema,
    missing_policy_schema,
    resample_schema,
    timestamp_jitter_correct_schema,
]


_TOOL_SPECS: list[tuple[Callable[..., dict], dict[str, Any]]] = [
    (channel_correlation, channel_correlation_schema),
    (cross_correlation, cross_correlation_schema),
    (dtw_distance, dtw_distance_schema),
    (granger_causality, granger_causality_schema),
    (shape_similarity, shape_similarity_schema),
    (anomaly_detection, anomaly_detection_schema),
    (forecaster, forecaster_schema),
    (autocorr, autocorr_schema),
    (datapoint_value, datapoint_value_schema),
    (diff_transform, diff_transform_schema),
    (interpolate, interpolate_schema),
    (quantile_value, quantile_value_schema),
    (rolling_stat, rolling_stat_schema),
    (series_info, series_info_schema),
    (summary_stats, summary_stats_schema),
    (volatility, volatility_schema),
    (wavelet_transform, wavelet_transform_schema),
    (change_point_detector, change_point_detector_schema),
    (noise_profile, noise_profile_schema),
    (seasonality_detector, seasonality_detector_schema),
    (spike_detector, spike_detector_schema),
    (stationarity_test, stationarity_test_schema),
    (trend_classifier, trend_classifier_schema),
    (align_asof, align_asof_schema),
    (event_map, event_map_schema),
    (gap_detect, gap_detect_schema),
    (irregularity_score, irregularity_score_schema),
    (missing_policy, missing_policy_schema),
    (resample, resample_schema),
    (timestamp_jitter_correct, timestamp_jitter_correct_schema),
]

_TOOL_REGISTRY: dict[str, Callable[..., dict]] = {}
_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {}

for _tool_fn, _tool_schema in _TOOL_SPECS:
    _schema_name = _tool_schema["name"]
    _function_name = _tool_fn.__name__
    _TOOL_SCHEMAS[_schema_name] = _tool_schema
    for _key in {
        _schema_name,
        _schema_name.lower(),
        _function_name,
        _function_name.lower(),
    }:
        _TOOL_REGISTRY[_key] = _tool_fn


class UnknownToolError(ValueError):
    """Raised when a requested tool name is not registered."""


def get_tool(tool_name: str) -> Callable[..., dict]:
    """Resolve a public tool callable by schema name or function name."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name must be a non-empty string")
    normalized = tool_name.strip()
    tool_fn = _TOOL_REGISTRY.get(normalized) or _TOOL_REGISTRY.get(normalized.lower())
    if tool_fn is None:
        available = sorted(schema["name"] for schema in tools)
        raise UnknownToolError(f"Unknown tool '{tool_name}'. Available tools: {available}")
    return tool_fn


def get_tool_schema(tool_name: str) -> dict[str, Any]:
    """Resolve a public tool schema by schema name or function name."""
    tool_fn = get_tool(tool_name)
    schema_name = next(
        (schema["name"] for fn, schema in _TOOL_SPECS if fn is tool_fn),
        None,
    )
    if schema_name is None:
        raise UnknownToolError(
            f"Tool '{tool_name}' is registered but has no schema in _TOOL_SPECS."
        )
    return _TOOL_SCHEMAS[schema_name]


def tool_executor(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict:
    """Execute a registered tool by name with dict-style or keyword arguments."""
    if arguments is not None and not isinstance(arguments, dict):
        raise ValueError("arguments must be a dictionary when provided")
    if arguments is not None and kwargs:
        overlap = sorted(set(arguments) & set(kwargs))
        if overlap:
            raise ValueError(
                f"Duplicate argument(s) provided in both arguments and kwargs: {overlap}"
            )

    call_args: dict[str, Any] = {}
    if arguments is not None:
        call_args.update(arguments)
    if kwargs:
        call_args.update(kwargs)

    tool_fn = get_tool(tool_name)
    return tool_fn(**call_args)


__all__ = [
    "align_asof",
    "anomaly_detection",
    "autocorr",
    "change_point_detector",
    "channel_correlation",
    "cross_correlation",
    "datapoint_value",
    "diff_transform",
    "dtw_distance",
    "event_map",
    "forecaster",
    "gap_detect",
    "get_tool",
    "get_tool_schema",
    "granger_causality",
    "interpolate",
    "irregularity_score",
    "missing_policy",
    "noise_profile",
    "quantile_value",
    "resample",
    "rolling_stat",
    "seasonality_detector",
    "series_info",
    "shape_similarity",
    "spike_detector",
    "stationarity_test",
    "summary_stats",
    "timestamp_jitter_correct",
    "tool_executor",
    "tools",
    "trend_classifier",
    "UnknownToolError",
    "volatility",
    "wavelet_transform",
]
