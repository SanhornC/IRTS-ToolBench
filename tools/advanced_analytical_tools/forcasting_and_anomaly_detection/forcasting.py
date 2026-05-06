"""Claude-style forecasting tool backed by the bundled LightGTS model."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM

_MODULE_DIR = Path(__file__).resolve().parent
_LIGHTGTS_DIR = _MODULE_DIR / "LightGTS"
_MODEL_DIR = _LIGHTGTS_DIR / "LightGTS-huggingface"

if str(_LIGHTGTS_DIR) not in sys.path:
    sys.path.insert(0, str(_LIGHTGTS_DIR))

_MODEL: Any = None
_LIGHTGTS_CLASSES: tuple[type[Any], type[Any]] | None = None
_COMPATIBILITY_NOTE = (
    "The bundled LightGTS generation path requires stride_len and inference_patch_len "
    "to equal patch_len. Public tool calls should set patch_len only; compatibility "
    "arguments are filled from patch_len when omitted."
)


def _load_lightgts_classes() -> tuple[type[Any], type[Any]]:
    """Import LightGTS config/model classes lazily to avoid import-time hard failures."""
    global _LIGHTGTS_CLASSES
    if _LIGHTGTS_CLASSES is not None:
        return _LIGHTGTS_CLASSES
    try:
        from configuration_LightGTS import LightGTSConfig  # type: ignore
        from modeling_LightGTS import LightGTSForPrediction  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "LightGTS python modules are missing. Expected files like "
            "configuration_LightGTS.py and modeling_LightGTS.py under "
            f"{_LIGHTGTS_DIR}."
        ) from exc
    _LIGHTGTS_CLASSES = (LightGTSConfig, LightGTSForPrediction)
    return _LIGHTGTS_CLASSES


def _register_lightgts() -> None:
    """Register custom LightGTS classes with Hugging Face auto factories."""
    LightGTSConfig, LightGTSForPrediction = _load_lightgts_classes()
    try:
        AutoConfig.register("LightGTS", LightGTSConfig)
    except ValueError as exc:
        if "LightGTS" not in str(exc):
            raise
    try:
        AutoModelForCausalLM.register(LightGTSConfig, LightGTSForPrediction)
    except ValueError as exc:
        if "LightGTSConfig" not in str(exc):
            raise


def _load_model() -> Any:
    """Load and cache the bundled forecasting model."""
    global _MODEL
    if _MODEL is None:
        if not _MODEL_DIR.exists():
            raise FileNotFoundError(f"Bundled LightGTS model directory not found: {_MODEL_DIR}")
        _load_lightgts_classes()
        _register_lightgts()
        _MODEL = AutoModelForCausalLM.from_pretrained(
            str(_MODEL_DIR),
            local_files_only=True,
        )
        _MODEL.eval()
    return _MODEL


def _require_positive_int(value: Any, name: str) -> int:
    """Validate a strictly positive integer argument."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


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


def _channel_labels(num_channels: int) -> list[str]:
    """Return stable channel labels for forecast outputs."""
    return [f"channel_{idx}" for idx in range(num_channels)]


def _to_python_matrix(values: np.ndarray) -> list[list[float]]:
    """Convert a 2D numeric array into JSON-friendly Python floats."""
    return np.asarray(values, dtype=float).tolist()


@torch.no_grad()
def forecaster(
    values: list[list[float]] | np.ndarray,
    forecast_horizon: int,
    patch_len: int = 48,
    stride_len: int | None = None,
    inference_patch_len: int | None = None,
) -> dict:
    """Generate a multichannel forecast using the bundled zero-shot LightGTS model."""
    arr = _to_2d_values(values)
    forecast_horizon = _require_positive_int(forecast_horizon, "forecast_horizon")
    patch_len = _require_positive_int(patch_len, "patch_len")
    stride_len = patch_len if stride_len is None else _require_positive_int(stride_len, "stride_len")
    inference_patch_len = (
        patch_len
        if inference_patch_len is None
        else _require_positive_int(inference_patch_len, "inference_patch_len")
    )

    if stride_len != patch_len:
        raise ValueError(
            "stride_len must equal patch_len for the current bundled LightGTS reshape path"
        )
    if inference_patch_len != patch_len:
        raise ValueError(
            "inference_patch_len must equal patch_len because the bundled generation path "
            "does not independently use inference_patch_len"
        )
    if arr.shape[0] < patch_len:
        raise ValueError("values must contain at least patch_len timesteps")
    if arr.shape[0] % patch_len != 0:
        raise ValueError("values length must be divisible by patch_len")

    model = _load_model()
    inputs = torch.as_tensor(arr, dtype=torch.float32).unsqueeze(0)
    outputs = model.generate(
        inputs,
        patch_len=patch_len,
        stride_len=stride_len,
        max_output_length=forecast_horizon,
        inference_patch_len=inference_patch_len,
    )
    forecast = outputs.squeeze(0).detach().cpu().numpy() # type: ignore

    return {
        "status": "ok",
        "forecast_horizon": forecast_horizon,
        "input_length": int(arr.shape[0]),
        "num_channels": int(arr.shape[1]),
        "patch_len": patch_len,
        "stride_len": stride_len,
        "inference_patch_len": inference_patch_len,
        "channel_names": _channel_labels(arr.shape[1]),
        "forecast": _to_python_matrix(forecast),
        "compatibility_note": _COMPATIBILITY_NOTE,
    }


claude_schema: dict = {
    "name": "FORECASTER",
    "description": "Generate multichannel forecasts with the bundled zero-shot LightGTS model.",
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
                "description": "Time series values as shape (T,) or (T, C).",
            },
            "forecast_horizon": {
                "type": "integer",
                "minimum": 1,
                "description": "Number of future timesteps to predict for every channel.",
            },
            "patch_len": {
                "type": "integer",
                "minimum": 1,
                "description": "Patch length used by the bundled model. The input length must be divisible by this value; internal stride and inference patch length are set to the same value.",
            },
        },
        "required": ["values", "forecast_horizon"],
    },
}
