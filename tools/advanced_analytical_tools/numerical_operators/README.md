# Numerical Operators

This folder implements the following advanced analytical tools requested for `advanced-analytical-tools/numerical-operators`:

- `series_info`
- `datapoint_value`
- `summary_stats`
- `autocorr`
- `rolling_stat`
- `quantile_value`
- `volatility`
- `return_calc` removed per follow-up request

## Prompt Notes

Original request summary:

- Create similar Claude-style schemas and full Python functions for numerical operator tools.
- Build them under `tools/advanced-analytical-tools/numerical-operators`.
- Exclude `return_calc` after the follow-up update.
- Add a local doc capturing the prompt and the answers to the implementation questions.

## Locked-In Implementation Answers

- Primary series shape: 2D values plus optional timestamps.
  `values` are accepted as `list[list[float]]` or `np.ndarray` and normalized to shape `(T, C)`. Univariate inputs are reshaped to `(T, 1)`.
- NaN handling: ignore NaNs by default.
  The implementations use NaN-aware statistics where applicable and report missingness separately instead of failing or imputing by default.
- Timestamp lookup behavior: exact match only.
  `datapoint_value` requires an exact numeric timestamp match when lookup is timestamp-based.
