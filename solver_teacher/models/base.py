"""PDEFoundationModel — Protocol for PDE foundation model wrappers.

All FM wrappers must implement this interface so that SaTTrainer
can consume them uniformly.
"""

from __future__ import annotations

import abc
from typing import Optional

import torch
import torch.nn as nn


class PDEFoundationModel(nn.Module, abc.ABC):
    """Abstract base class for PDE foundation model wrappers.

    Subclasses wrap concrete architectures (e.g. P3D)
    into a standard single-step predictor with autoregressive rollout.
    """

    @abc.abstractmethod
    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Single-step prediction.

        Args:
            u: Input state tensor of shape ``[B, C, *spatial]``.

        Returns:
            Predicted next state of shape ``[B, C, *spatial]``.
        """
        ...

    @torch.no_grad()
    def rollout(self, u0: torch.Tensor, K: int) -> torch.Tensor:
        """Autoregressive rollout for *K* steps.

        Args:
            u0: Initial condition ``[B, C, *spatial]``.
            K: Number of prediction steps.

        Returns:
            Trajectory ``[B, K, C, *spatial]`` (does **not** include u0).
        """
        frames = []
        u = u0
        for _ in range(K):
            u = self.forward(u)
            frames.append(u)
        return torch.stack(frames, dim=1)

    @classmethod
    @abc.abstractmethod
    def from_pretrained(cls, path: str, **kwargs) -> "PDEFoundationModel":
        """Load model from a checkpoint.

        Args:
            path: Path to checkpoint file or directory.

        Returns:
            Initialized model instance.
        """
        ...

    @property
    def time_step(self) -> Optional[float]:
        """Expected macro time step (Δt) per forward call.

        If the model was trained with a specific temporal stride, return
        it here so the trainer can validate alignment with the solver's
        ``macro_dt``.  Models that are dt-agnostic (e.g. P3D in supervised
        mode, where dt is implicit in the training data)
        return ``None``.
        """
        return None

    @property
    def spatial_dims(self) -> int:
        return 2

    @property
    def num_channels(self) -> int:
        return 1
