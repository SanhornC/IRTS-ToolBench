# Correlation Analyzer

This folder implements the following advanced analytical tools requested for
`advanced-analytical-tools/correlation-analyzer`:

- `channel_correlation`
- `cross_correlation`
- `dtw_distance`
- `shape_similarity`
- `granger_causality`

## Prompt Notes

Original request summary:

- Create Claude-style schemas and full Python functions for five
  correlation-analyzer tools.
- Build them under `tools/advanced-analytical-tools/correlation-analyzer`.
- Keep the implementation NumPy-only without introducing new dependencies.
- Match the general structure and output style used by the existing
  numerical-operator and pattern-detector tools.

## Locked-In Implementation Answers

- Primary series shape: 2D values with optional univariate input.
  `values` are accepted as `list[list[float]]` or `np.ndarray` and normalized to
  shape `(T, C)`. Univariate inputs are reshaped to `(T, 1)`.
- Channel selection: zero-based integer indices.
  Pairwise tools use `channel_1` and `channel_2`, while Granger uses
  `cause_channel` and `effect_channel`.
- NaN handling: ignore invalid pairs where feasible.
  Pairwise tools mask out rows where either selected channel is NaN and return
  top-level `status="insufficient_data"` when too few usable observations
  remain.
- Statistical fidelity: lightweight NumPy approximations only.
  `channel_correlation(..., method="spearman")` ranks values using a NumPy-only
  average-rank implementation.
  `granger_causality` reports `implementation="numpy_approx"` because it is an
  OLS-based approximation rather than a full statsmodels hypothesis test.
- Shape normalization:
  `shape_similarity` uses z-score normalization internally; the public schema
  does not expose a single-option normalization selector.

## Tool Summaries

- `channel_correlation(channel_1, channel_2, lag, method)`
  Computes lagged Pearson or Spearman correlation between two channels.
  Positive lag compares `channel_1[t]` against `channel_2[t + lag]`.
- `cross_correlation(channel_1, channel_2, max_lag)`
  Evaluates Pearson correlation across lags in `[-max_lag, max_lag]` and
  returns the best lag by absolute correlation.
- `dtw_distance(channel_1, channel_2, distance_metric)`
  Computes Dynamic Time Warping distance after dropping pairwise-missing rows
  from the selected channels.
- `shape_similarity(channel_1, channel_2)`
  Standardizes both channels with z-scores and computes a normalized
  correlation-style similarity score that is invariant to scale and offset.
- `granger_causality(cause_channel, effect_channel, max_lag)`
  Fits restricted and full lagged linear models for each lag order and reports
  an approximate F-style improvement score plus a simple `granger_causes`
  decision threshold.
