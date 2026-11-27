"""SaT trainer package.

Provides the core training loop (SaTTrainer), configuration (SaTConfig),
and callback system for Solver-as-Teacher training of PDE Foundation Models.
"""

from .config import SaTConfig
from .trainer import SaTTrainer
from .callbacks import (
    SaTCallback,
    LoggingCallback,
    CheckpointCallback,
    EarlyStoppingCallback,
    NaNDetectionCallback,
    TrainingCurvesCallback,
)

__all__ = [
    "SaTConfig",
    "SaTTrainer",
    "SaTCallback",
    "LoggingCallback",
    "CheckpointCallback",
    "EarlyStoppingCallback",
    "NaNDetectionCallback",
    "TrainingCurvesCallback",
]
