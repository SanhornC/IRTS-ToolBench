# Pattern Detector

This folder implements the following advanced analytical tools requested for
`advanced-analytical-tools/pattern-detector`:

- `trend_classifier`
- `seasonality_detector`
- `change_point_detector`
- `noise_profile`
- `stationarity_test`
- `spike_detector`

## Prompt Notes

Original request summary:

- Create Claude-style schemas and full Python functions for six pattern-detector tools.
- Build them under `tools/advanced-analytical-tools/pattern-detector`.
- Keep the implementation NumPy-only without introducing new dependencies.
- Support multichannel inputs in the same general style as the numerical operators.

## Locked-In Implementation Answers

- Primary series shape: 2D values plus optional timestamps.
  `values` are accepted as `list[list[float]]` or `np.ndarray` and normalized to
  shape `(T, C)`. Univariate inputs are reshaped to `(T, 1)`.
- Channel-wise outputs: every detector returns `channel_names` plus a `results`
  list aligned to those channels.
- NaN handling: ignore NaNs where feasible.
  Channels with too little usable data return per-channel
  `"status": "insufficient_data"` instead of failing the whole call.
- Bounded analysis applies only to `trend_classifier` and `noise_profile`.
  These tools use optional `start`, `end`, `bound_type`, and `timestamps`
  fields rather than the earlier ambiguous `window` wording.
- Bound semantics:
  `bound_type="index"` uses `[start, end)`.
  `bound_type="timestamp"` selects rows where `start <= timestamp < end`.
- Statistical fidelity: lightweight NumPy approximations only.
  `stationarity_test` provides approximate ADF/KPSS-style statistics and reports
  `implementation="numpy_approx"` in the top-level output.

## Tool Summaries

- `trend_classifier(start, end, bound_type, timestamps)`
  Fits a least-squares trend line per channel and classifies the interval as
  `up`, `down`, or `flat`.
- `seasonality_detector(max_period)`
  Scores candidate periods using normalized autocorrelation and returns an
  estimated dominant period plus `weak` or `strong` seasonality strength.
- `change_point_detector(target, selection_mode, n_change_points, score_threshold)`
  Detects local maxima in mean-shift or variance-shift scores and returns the
  kept change-point indices. Use `selection_mode="top_n"` with
  `n_change_points`, or `selection_mode="threshold"` with `score_threshold`.
- `noise_profile(start, end, bound_type, timestamps)`
  Computes lag-1 autocorrelation and labels each channel as `white` or `red`.
- `stationarity_test(test)`
  Runs approximate `adf` or `kpss` stationarity tests and returns
  `stationary` or `nonstationary`.
- `spike_detector(threshold, min_sep, timestamps)`
  Uses robust z-scores from median and MAD to locate spikes and dips with
  separation filtering.
