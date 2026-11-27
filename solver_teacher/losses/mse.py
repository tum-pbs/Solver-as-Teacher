"""Mean squared error between student predictions and their targets."""

import logging
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .channel_weights import apply_channel_weights, parse_channel_weights

logger = logging.getLogger(__name__)


class MSECorrectionLoss(nn.Module):
    """Per-step MSE between student prediction and target.

    Parameters
    ----------
    weight : float
        Scalar multiplier applied to the final loss value.
    channel_weights : sequence of float, optional
        Per-channel non-negative multipliers, one per state channel. ``None``
        (the default) is the plain unweighted MSE; see
        :mod:`solver_teacher.losses.channel_weights`.
    """

    def __init__(
        self,
        weight: float = 1.0,
        channel_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.weight = weight
        # A buffer, so the weights follow the module across .to(device).
        self.register_buffer("channel_weights", parse_channel_weights(channel_weights))

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, **kwargs
    ) -> dict[str, torch.Tensor]:
        """Compute MSE loss.

        Args:
            pred: ``[B, C, *spatial]`` predicted field.
            target: Same shape as *pred*.

        Returns:
            Dict with ``"mse"`` key mapping to the weighted scalar loss.
        """
        if self.channel_weights is None:
            loss = F.mse_loss(pred, target)
        else:
            loss = apply_channel_weights((pred - target) ** 2, self.channel_weights)
        return {"mse": loss * self.weight}
