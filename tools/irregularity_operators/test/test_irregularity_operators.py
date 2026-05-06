"""Smoke and edge-case tests for irregularity operator tool modules."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_module(module_name: str):
    return importlib.import_module(f"tools.irregularity_operators.{module_name}")


def _assert_value_error(label: str, fn: Callable[[], Any]) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for {label}")


def _item_schema_allows_null(schema: dict[str, Any], property_name: str) -> bool:
    item_schema = schema["input_schema"]["properties"][property_name]["items"]
    if item_schema.get("type") == "null":
        return True
    if isinstance(item_schema.get("type"), list) and "null" in item_schema["type"]:
        return True
    return any(option.get("type") == "null" for option in item_schema.get("anyOf", []))


def test_align_asof() -> None:
    mod = _load_module("align_asof")
    aligned = mod.align_asof(
        left_timestamps=[1.0, 2.0, 4.0],
        right_timestamps=[3.8, 0.5, 2.2],
        right_values=[30.0, 10.0, 20.0],
        left_values=[100.0, None, 400.0],
        direction="nearest",
        tolerance=0.5,
    )
    assert aligned["matched_count"] == 3
    assert aligned["aligned"][1]["matched_right_value"] == 20.0
    assert aligned["aligned"][1]["left_value"] is None
    assert aligned["matched_right_indices"] == [1, 2, 0]
    assert aligned["unique_matched_right_indices"] == [0, 1, 2]

    backward = mod.align_asof(
        left_timestamps=[1.0, 2.0, 4.0],
        right_timestamps=[0.5, 2.2, 3.8],
        right_values=[10.0, 20.0, 30.0],
    )
    assert backward["aligned"][1]["matched_right_value"] == 10.0

    forward = mod.align_asof(
        left_timestamps=[1.0, 2.0, 4.0],
        right_timestamps=[0.5, 2.2, 3.8],
        right_values=[10.0, 20.0, 30.0],
        direction="forward",
    )
    assert forward["aligned"][1]["matched_right_value"] == 20.0
    assert forward["aligned"][2]["matched"] is False

    many_to_one = mod.align_asof(
        left_timestamps=[1.0, 1.2, 2.0],
        right_timestamps=[1.0],
        right_values=[10.0],
        direction="backward",
        tolerance=0.3,
    )
    assert many_to_one["matched_right_indices"] == [0, 0]
    assert many_to_one["unique_matched_right_indices"] == [0]
    assert many_to_one["right_match_counts"] == [{"right_index": 0, "match_count": 2}]
    assert "duplicates" in many_to_one["matched_right_indices_note"]

    _assert_value_error(
        "right value length mismatch",
        lambda: mod.align_asof([1.0], [1.0, 2.0], [10.0]),
    )
    assert mod.claude_schema["input_schema"]["required"] == [
        "left_timestamps",
        "right_timestamps",
        "right_values",
    ]
    assert _item_schema_allows_null(mod.claude_schema, "right_values")


def test_event_map() -> None:
    mod = _load_module("event_map")
    mapped = mod.event_map(
        observation_timestamps=[1.1, 2.9, 6.0],
        event_timestamps=[5.0, 1.0, 3.0],
        mapping_mode="nearest",
        tolerance=0.3,
    )
    assert mapped["mapped_count"] == 2
    assert mapped["unmapped_count"] == 1
    assert mapped["mappings"][0]["event_index"] == 1

    previous = mod.event_map([0.5, 3.5], [1.0, 3.0], mapping_mode="previous")
    assert previous["mappings"][0]["mapped"] is False
    assert previous["mappings"][1]["event_timestamp"] == 3.0

    next_event = mod.event_map([0.5, 3.5], [1.0, 3.0], mapping_mode="next")
    assert next_event["mappings"][0]["event_timestamp"] == 1.0
    assert next_event["mappings"][1]["mapped"] is False

    _assert_value_error("bad mapping mode", lambda: mod.event_map([1.0], [1.0], "bad"))
    assert mod.claude_schema["input_schema"]["required"] == [
        "observation_timestamps",
        "event_timestamps",
    ]


def test_gap_detect() -> None:
    mod = _load_module("gap_detect")
    gaps = mod.gap_detect(
        timestamps=[0.0, 1.0, 2.0, 10.0, 11.0],
        gap_threshold=3.0,
        min_gap_length=3.0,
    )
    assert gaps["gap_count"] == 1
    assert gaps["gaps"][0]["gap_length"] == 8.0
    assert gaps["gaps"][0]["missing_interval_estimate"] == 7

    unsorted = mod.gap_detect(timestamps=[2.0, 0.0, 1.0])
    assert unsorted["sorted_input"] is False
    assert unsorted["gap_count"] == 0

    singleton = mod.gap_detect(timestamps=[5.0])
    assert singleton["interval_count"] == 0
    assert singleton["gap_count"] == 0

    _assert_value_error("negative gap threshold", lambda: mod.gap_detect([1.0, 2.0], -1.0))
    assert mod.claude_schema["input_schema"]["required"] == ["timestamps"]


def test_irregularity_score() -> None:
    mod = _load_module("irregularity_score")
    irregularity = mod.irregularity_score(
        timestamps=[0.0, 1.0, 3.0, 6.0],
        components=["gap_variance", "timestamp_cv"],
        normalize=True,
    )
    assert set(irregularity["components"]) == {"gap_variance", "timestamp_cv"}
    assert irregularity["combined_score"] >= 0.0

    default_components = mod.irregularity_score([0.0, 1.0, 2.0])
    assert list(default_components["components"]) == [
        "gap_variance",
        "timestamp_cv",
    ]
    assert default_components["components"]["gap_variance"]["score"] == 0.0
    assert default_components["combined_score"] == 0.0

    sparse_regular = mod.irregularity_score([0.0, 100.0, 200.0, 300.0])
    assert sparse_regular["combined_score"] == 0.0

    sparsity = mod.irregularity_score(
        [0.0, 100.0, 200.0, 300.0],
        components=["sampling_sparsity"],
    )
    assert sparsity["components"]["sampling_sparsity"]["raw_value"] == 100.0
    assert sparsity["components"]["sampling_sparsity"]["score"] > 0.99

    _assert_value_error(
        "unknown component",
        lambda: mod.irregularity_score([0.0, 1.0], components=["bad"]),
    )
    assert mod.claude_schema["input_schema"]["required"] == ["timestamps"]


def test_missing_policy() -> None:
    mod = _load_module("missing_policy")
    missing = mod.missing_policy(
        values=[1.0, np.nan, 3.0, np.nan],
        missingness_type="MCAR",
        observed_mask=None,
        fill_strategy="mean",
        fill_value=None,
    )
    assert missing["missing_count"] == 2
    assert missing["output_values"][1] == 2.0
    assert missing["imputed_indices"] == [1, 3]

    mar = mod.missing_policy(
        values=[None, 2.0, None, 4.0],
        missingness_type="MAR",
    )
    assert mar["fill_strategy"] == "forward_fill"
    assert mar["output_values"][0] is None
    assert mar["output_values"][2] == 2.0
    assert mar["imputed_indices"] == [2]

    mnar = mod.missing_policy(
        values=[{"x": None}, {"x": 2.0}, None],
        missingness_type="MNAR",
    )
    assert mnar["fill_strategy"] == "mask_only"
    assert mnar["observed_mask"] == [False, True, False]
    assert mnar["imputed_indices"] == []

    partial_dict = mod.missing_policy(
        values=[{"a": 1.0, "b": 2.0}, {"a": None}, None],
        missingness_type="MCAR",
        fill_strategy="mean",
    )
    assert partial_dict["output_values"][1] == {"a": 1.0}
    assert partial_dict["output_values"][2] == {"a": 1.0, "b": 2.0}

    _assert_value_error(
        "mask length mismatch",
        lambda: mod.missing_policy([1.0, None], "MCAR", observed_mask=[True]),
    )
    assert mod.claude_schema["input_schema"]["required"] == ["values", "missingness_type"]
    assert _item_schema_allows_null(mod.claude_schema, "values")


def test_resample() -> None:
    mod = _load_module("resample")
    resampled = mod.resample(
        timestamps=[0.0, 0.5, 2.1, 2.9],
        values=[1.0, 3.0, 5.0, 7.0],
        target_interval=1.0,
        aggregation="mean",
        interpolation="linear",
    )
    assert resampled["output_count"] == 3
    assert resampled["values"] == [2.0, 4.0, 6.0]
    assert resampled["interpolation_applied_count"] == 1

    object_payload = mod.resample(
        timestamps=[0.0, 0.5, 1.0],
        values=[None, {"x": 2.0}, {"x": 4.0}],
        target_interval=1.0,
        aggregation="first",
        interpolation=None,
    )
    assert object_payload["payload_type"] == "object"
    assert object_payload["values"][0] == {"x": 2.0}

    nearest = mod.resample(
        timestamps=[0.0, 2.0],
        values=[1.0, 5.0],
        target_interval=1.0,
        interpolation="nearest",
    )
    assert nearest["values"] == [1.0, 1.0, 5.0]

    _assert_value_error(
        "non-positive target interval",
        lambda: mod.resample([1.0], [1.0], 0.0),
    )
    assert mod.claude_schema["input_schema"]["required"] == [
        "timestamps",
        "values",
        "target_interval",
    ]
    assert "exclusiveMinimum" not in mod.claude_schema["input_schema"]["properties"]["target_interval"]
    assert _item_schema_allows_null(mod.claude_schema, "values")


def test_timestamp_jitter_correct() -> None:
    mod = _load_module("timestamp_jitter_correct")
    corrected = mod.timestamp_jitter_correct(
        timestamps=[0.0, 1.1, 2.1, 3.2],
        reference_cadence=1.0,
        anchor_timestamps=None,
        correction_mode="snap",
    )
    assert len(corrected["corrected_timestamps"]) == 4
    assert corrected["estimated_cadence"] == 1.0
    assert corrected["corrected_timestamps"] == [0.0, 1.0, 2.0, 3.0]
    assert np.isclose(corrected["estimated_total_drift"], 0.2)
    assert corrected["residual_total_drift"] == 0.0

    unsorted = mod.timestamp_jitter_correct(
        timestamps=[2.1, 0.0, 1.1],
        reference_cadence=1.0,
    )
    assert unsorted["sorted_input"] is False
    assert unsorted["corrected_timestamps"] == [2.0, 0.0, 1.0]

    anchored = mod.timestamp_jitter_correct(
        timestamps=[0.0, 1.2, 2.4],
        anchor_timestamps=[0.0, 1.0, 2.0],
        correction_mode="drift_only",
    )
    assert anchored["used_anchor_timestamps"] is True
    assert anchored["estimated_cadence"] == 1.0
    assert np.allclose(anchored["corrected_timestamps"], [0.0, 1.0, 2.0])
    assert np.isclose(anchored["estimated_total_drift"], 0.4)
    assert np.isclose(anchored["residual_total_drift"], 0.0)

    _assert_value_error(
        "anchor length mismatch",
        lambda: mod.timestamp_jitter_correct([0.0, 1.0], anchor_timestamps=[0.0]),
    )
    assert mod.claude_schema["input_schema"]["required"] == ["timestamps"]
    assert "exclusiveMinimum" not in mod.claude_schema["input_schema"]["properties"]["reference_cadence"]


def main() -> None:
    test_align_asof()
    test_event_map()
    test_gap_detect()
    test_irregularity_score()
    test_missing_policy()
    test_resample()
    test_timestamp_jitter_correct()
    print("irregularity operator tests passed")


if __name__ == "__main__":
    main()
