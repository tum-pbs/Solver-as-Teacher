"""Sobolev loss for periodic PDE fields."""

import logging
from typing import Optional, Sequence

import torch
import torch.nn as nn

from .channel_weights import apply_channel_weights, parse_channel_weights

logger = logging.getLogger(__name__)


class SobolevLoss(nn.Module):
    """Squared Sobolev H^s norm of the error in Fourier space (2D / 3D auto-detected).

    loss = mean of (1 + |k|^2)^s * |FFT(pred - target)|^2
    over all modes, channels and samples.

    - The FFT is orthonormal, so s = 0 gives the MSE.
    - k is the frequency in cycles per grid cell; each component is in [-1/2, 1/2].

    Parameters
    ----------
    order : int
        Sobolev order *s* (0, 1, or 2 are typical).
    weight : float
        Scalar multiplier applied to the final loss value.
    channel_weights : sequence of float, optional
        Per-channel non-negative multipliers, one per state channel. ``None``
        (the default) weights all channels equally. See
        :mod:`solver_teacher.losses.channel_weights` for the convention.
    """

    def __init__(
        self,
        order: int = 1,
        weight: float = 1.0,
        channel_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.order = order
        self.weight = weight
        self.register_buffer("channel_weights", parse_channel_weights(channel_weights))
        self._freq_weight_cache: dict = {}

    def _get_freq_weights(
        self, spatial: tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        """Compute ``(1 + |k|²)^s`` weight grid, cached per resolution."""
        key = (*spatial, device)
        if key not in self._freq_weight_cache:
            freq_1d = [torch.fft.fftfreq(s, device=device) for s in spatial]
            # Build N-D meshgrid and compute |k|²
            grids = torch.meshgrid(*freq_1d, indexing="ij")
            k_sq = sum(g**2 for g in grids)  # [*spatial]
            w = (1.0 + k_sq) ** self.order
            self._freq_weight_cache[key] = w
        return self._freq_weight_cache[key]

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, **kwargs
    ) -> dict[str, torch.Tensor]:
        """Compute Sobolev loss.

        Args:
            pred: ``[B, C, *spatial]`` predicted field (2D or 3D).
            target: Same shape as *pred*.

        Returns:
            Dict with ``"sobolev"`` key mapping to the weighted scalar loss.
        """
        diff = pred - target
        spatial = diff.shape[2:]
        ndim = len(spatial)

        if ndim not in (2, 3):
            raise ValueError(
                f"Expected 2D or 3D spatial dims, got {ndim}D "
                f"(tensor shape {diff.shape})"
            )

        fft_dims = list(range(2, 2 + ndim))

        # N-D FFT — use ortho normalization so |FFT|² has the same scale
        # as |x|² (Parseval identity without the N factor).
        diff_fft = torch.fft.fftn(diff, dim=fft_dims, norm="ortho")

        # Frequency weights: [*spatial]
        w = self._get_freq_weights(spatial, diff.device)

        # Weighted power: average over all dims (channel-weighted if configured)
        power = (diff_fft.real**2 + diff_fft.imag**2) * w
        loss = apply_channel_weights(power, self.channel_weights)

        return {"sobolev": loss * self.weight}
