"""Claude-style anomaly detection tool backed by the bundled DADA model."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

_MODULE_DIR = Path(__file__).resolve().parent
_HF_HOME = Path(os.environ.get("TMPDIR", "/tmp")) / "irts-hf-home" / "dada-anomaly-detection"

_MODEL_DIR = _MODULE_DIR / "DADA" / "DADA"
_MODEL: Any | None = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MSE_CRITERION = torch.nn.MSELoss(reduction="none")
_COMPATIBILITY_NOTE = (
    "The bundled DADA checkpoint is designed around 100-step inference windows. "
    "Longer inputs are chunked into 100-step windows, and shorter inputs are padded "
    "to one window before scoring, which can be less reliable than using at least 100 timesteps."
)


def _load_model() -> Any:
    """Load and cache the bundled DADA model."""
    global _MODEL
    if _MODEL is None:
        if not _MODEL_DIR.exists():
            raise FileNotFoundError(f"Bundled DADA model directory not found: {_MODEL_DIR}")
        os.environ.setdefault("HF_HOME", str(_HF_HOME))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(_HF_HOME / "transformers"))
        from transformers import AutoConfig, AutoModel

        AutoConfig.from_pretrained(
            str(_MODEL_DIR),
            trust_remote_code=True,
            local_files_only=True,
        )
        _MODEL = AutoModel.from_pretrained(
            str(_MODEL_DIR),
            trust_remote_code=True,
            local_files_only=True,
        )
        _MODEL.to(_DEVICE) # type: ignore
        _MODEL.eval() # type: ignore
    return _MODEL


def _config_int(value: Any, name: str) -> int:
    """Normalize DADA config values that may be stored as tuples/lists/scalars."""
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"{name} must contain exactly one value")
        value = value[0]
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must resolve to an integer")
    return int(value)


def _to_2d_values(values: list[list[float]] | np.ndarray) -> np.ndarray:
    """Normalize array-like values to a float ndarray of shape (T, C)."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("values must be a 1D or 2D numeric array-like object")
    if arr.shape[0] == 0:
        raise ValueError("values must contain at least one timestep")
    if arr.shape[1] == 0:
        raise ValueError("values must contain at least one channel")
    if not np.isfinite(arr).all():
        raise ValueError("values must contain only finite numeric entries")
    return arr


def _to_timestamps(timestamps: list[float] | np.ndarray | None, expected_length: int) -> np.ndarray | None:
    """Validate optional timestamps aligned to the input values."""
    if timestamps is None:
        return None
    ts = np.asarray(timestamps, dtype=float)
    if ts.ndim != 1:
        raise ValueError("timestamps must be a 1D numeric array-like object")
    if len(ts) != expected_length:
        raise ValueError("timestamps length must match the number of timesteps in values")
    if not np.isfinite(ts).all():
        raise ValueError("timestamps must contain only finite numeric entries")
    return ts


def _require_positive_number(value: Any, name: str) -> float:
    """Validate a strictly positive numeric argument."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive number")
    return result


def _channel_labels(num_channels: int) -> list[str]:
    """Return stable channel labels for outputs."""
    return [f"channel_{idx}" for idx in range(num_channels)]


def _to_python_list(values: np.ndarray) -> list[float]:
    """Convert a 1D numeric array into JSON-friendly Python floats."""
    return np.asarray(values, dtype=float).tolist()


def _selected_count(threshold: float, length: int) -> tuple[str, int]:
    """Interpret anomaly_threshold as either a ratio or a count."""
    if threshold <= 1:
        return "top_fraction", max(1, min(length, int(math.ceil(length * threshold))))
    return "top_count", max(1, min(length, int(math.floor(threshold))))


@torch.no_grad()
def anomaly_detection(
    values: list[list[float]] | np.ndarray,
    anomaly_threshold: int | float,
    timestamps: list[float] | np.ndarray | None = None,
) -> dict:
    """Detect anomalies using the bundled zero-shot DADA checkpoint."""
    arr = _to_2d_values(values)
    ts = _to_timestamps(timestamps, arr.shape[0])
    threshold = _require_positive_number(anomaly_threshold, "anomaly_threshold")

    model = _load_model()
    window_length = _config_int(model.config.seq_len, "seq_len")
    patch_len = _config_int(model.config.patch_len, "patch_len")

    window_scores: list[np.ndarray] = []
    for start in range(0, arr.shape[0], window_length):
        stop = min(start + window_length, arr.shape[0])
        chunk = arr[start:stop]
        valid_length = stop - start
        if valid_length < window_length:
            padded = np.zeros((window_length, arr.shape[1]), dtype=np.float32)
            padded[:valid_length] = chunk.astype(np.float32, copy=False)
            chunk = padded
        else:
            chunk = chunk.astype(np.float32, copy=False)

        batch_x = torch.as_tensor(chunk, dtype=torch.float32, device=_DEVICE).unsqueeze(0)
        score = model.infer(
            batch_x,
            anomaly_criterion=_MSE_CRITERION,
            norm=1,
            L=0,
        )
        chunk_scores = score.squeeze(0).detach().cpu().numpy()[:valid_length]
        window_scores.append(np.asarray(chunk_scores, dtype=float))

    anomaly_scores = np.concatenate(window_scores, axis=0)
    selection_mode, selected_count = _selected_count(threshold, arr.shape[0])
    ranked_indices = np.argsort(-anomaly_scores, kind="mergesort")[:selected_count]

    anomalies = []
    for rank, idx in enumerate(ranked_indices.tolist(), start=1):
        anomalies.append(
            {
                "rank": rank,
                "index": int(idx),
                "timestamp": None if ts is None else float(ts[idx]),
                "score": float(anomaly_scores[idx]),
            }
        )

    return {
        "status": "ok",
        "anomaly_threshold": threshold,
        "selection_mode": selection_mode,
        "selected_count": int(selected_count),
        "input_length": int(arr.shape[0]),
        "num_channels": int(arr.shape[1]),
        "channel_names": _channel_labels(arr.shape[1]),
        "window_length": int(window_length),
        "patch_len": int(patch_len),
        "timestamps_provided": ts is not None,
        "anomaly_scores": _to_python_list(anomaly_scores),
        "anomalies": anomalies,
        "compatibility_note": _COMPATIBILITY_NOTE,
    }


claude_schema: dict = {
    "name": "ANOMALY_DETECTION",
    "description": (
        "Detect anomalies with the bundled zero-shot DADA model. Best suited for time series "
        "with at least 100 timesteps; longer inputs are chunked into 100-step windows, and "
        "shorter inputs are padded and may be less reliable."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "values": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "number"},
                        {"type": "array", "items": {"type": "number"}},
                    ]
                },
                "description": (
                    "Time series values as shape (T,) or (T, C). This tool works best with at least "
                    "100 timesteps because the bundled DADA checkpoint scores 100-step windows."
                ),
            },
            "anomaly_threshold": {
                "type": "number",
                "minimum": 0,
                "description": (
                    "Positive anomaly selection threshold. Values in (0, 1] keep the top fraction of "
                    "timesteps; values greater than 1 keep the top count of timesteps."
                ),
            },
            "timestamps": {
                "type": ["array", "null"],
                "items": {"type": "number"},
                "description": "Optional timestamps aligned to values for reporting detected anomaly times.",
            },
        },
        "required": ["values", "anomaly_threshold"],
    },
}
