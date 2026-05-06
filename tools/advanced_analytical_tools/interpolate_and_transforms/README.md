# Interpolate And Transforms

This folder implements the following advanced analytical tools requested for
`advanced-analytical-tools/interpolate-and-transforms`:

- `interpolate`
- `diff_transform`
- `wavelet_transform`

## Prompt Notes

Original request summary:

- Create Claude-style schemas and full Python functions for three
  interpolation and transform tools.
- Build them under `tools/advanced_analytical_tools/interpolate_and_transforms`.
- Wire them into the package exports and the top-level tool registry.
- Add a local doc capturing the prompt and the locked implementation answers.

## Locked-In Implementation Answers

- Primary series shape: 2D values with optional univariate input.
  `values` are accepted as `list[list[float]]` or `np.ndarray` and normalized to
  shape `(T, C)`. Univariate inputs are reshaped to `(T, 1)`.
- Missing-value representation: NaNs in, `None` out.
  The tools accept NaN-marked missing values internally and serialize any
  unresolved missing outputs as JSON-friendly `None`.
- Interpolation scope: full-series, channel-wise transforms.
  These v1 tools do not expose range bounds or per-call channel selectors.
- Linear interpolation behavior:
  `interpolate(..., method="linear")` fills only interior missing spans that are
  bracketed by observed values and does not extrapolate at either edge.
- Spline interpolation behavior:
  `interpolate(..., method="spline")` uses SciPy natural cubic splines, requires
  at least four observed points in a channel, and raises a clear runtime error
  if SciPy is unavailable in the active interpreter.
- Forward-fill behavior:
  `interpolate(..., method="ffill")` propagates the most recent observed value
  forward and intentionally leaves leading missing values unresolved.
- Differencing behavior:
  `diff_transform` computes first-order differences only, returns a length
  `T - 1` output, and right-aligns timestamps to `timestamps[1:]` when provided.
- Wavelet behavior:
  `wavelet_transform` is a NumPy-only multilevel Haar (`db1`) decomposition with
  edge padding by repeating the last sample whenever a level has odd length.
- Wavelet NaN policy:
  channels containing NaNs are reported as `status="invalid_input"` instead of
  being imputed or rejected at the top level.

## Tool Summaries

- `interpolate(method, timestamps)`
  Imputes missing values per channel using linear interpolation, natural cubic
  spline interpolation, or forward-fill.
- `diff_transform(timestamps)`
  Computes first-order differences for each channel and preserves optional
  timestamps with right alignment.
- `wavelet_transform(levels)`
  Produces a multilevel Haar decomposition with final approximation
  coefficients, per-level detail coefficients, and per-level padded lengths.
