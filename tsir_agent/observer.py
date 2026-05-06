"""Observer: LLM + structured output producing an `Observation`.

A deterministic numeric pre-summary is computed locally to ground the LLM in
real statistics; the LLM then fills the Pydantic schema.
"""

from __future__ import annotations

import numpy as np

from .llm.base import LLMClient
from .prompts.observer import OBSERVER_SYSTEM, build_observer_user
from .schemas import Observation, TaskInput


def _numeric_pre_summary(task: TaskInput) -> str:
    ts = np.asarray(task.timestamps, dtype=float)
    if ts.size == 0:
        return "(empty timestamp vector)"
    order = np.argsort(ts)
    ts_sorted = ts[order]
    intervals = np.diff(ts_sorted) if ts_sorted.size >= 2 else np.array([0.0])

    if np.ndim(task.values) == 1:
        vals = np.asarray(task.values, dtype=float)
        channels = 1
        val_stats = (
            f"value_stats: n={vals.size}, "
            f"min={float(np.nanmin(vals)):.4g}, "
            f"max={float(np.nanmax(vals)):.4g}, "
            f"mean={float(np.nanmean(vals)):.4g}, "
            f"nan_frac={float(np.isnan(vals).mean()):.3f}"
        )
    else:
        vals = np.asarray(task.values, dtype=float)
        channels = vals.shape[0] if vals.ndim == 2 else len(task.values)
        val_stats = f"value_stats: multivariate with {channels} channels"

    span = float(ts_sorted[-1] - ts_sorted[0]) if ts_sorted.size >= 2 else 0.0
    density = float(ts_sorted.size / span) if span > 0 else float(ts_sorted.size)
    median_interval = float(np.median(intervals)) if intervals.size else 0.0
    short_frac = (
        float(np.mean(intervals < 0.5 * median_interval))
        if median_interval > 0 and intervals.size
        else 0.0
    )

    return (
        f"n_points: {ts_sorted.size}\n"
        f"channels: {channels}\n"
        f"time_span: [{float(ts_sorted[0]):.4g}, {float(ts_sorted[-1]):.4g}] (span={span:.4g})\n"
        f"density (pts per unit time): {density:.4g}\n"
        f"interval_stats: mean={float(np.mean(intervals)):.4g}, "
        f"median={median_interval:.4g}, "
        f"max={float(np.max(intervals)):.4g}, "
        f"p95={float(np.percentile(intervals, 95)):.4g}\n"
        f"short_interval_fraction (<0.5*median): {short_frac:.3f}\n"
        f"{val_stats}"
    )


class Observer:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def observe(self, task: TaskInput) -> Observation:
        pre = _numeric_pre_summary(task)
        return self.llm.structured(
            OBSERVER_SYSTEM,
            build_observer_user(pre, task.context, task.question),
            Observation,
        )
