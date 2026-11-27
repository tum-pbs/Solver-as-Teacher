"""Evaluation engine and metrics for PDE foundation models."""

from .metrics import (
    rmse,
    sobolev_h1_error,
    energy_spectrum_error,
    per_step_rmse,
    per_step_mse,
    valid_prediction_time,
)
from .engine import EvaluationEngine

__all__ = [
    "rmse",
    "sobolev_h1_error",
    "energy_spectrum_error",
    "per_step_rmse",
    "per_step_mse",
    "valid_prediction_time",
    "EvaluationEngine",
]
