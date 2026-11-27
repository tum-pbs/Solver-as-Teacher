"""Evaluation metrics for PDE prediction quality.

Reuses core implementations from :mod:`solver_teacher.losses` where possible
to avoid code duplication (Sobolev norm, energy spectrum).
"""

import torch
import torch.nn.functional as F

from solver_teacher.losses.sobolev import SobolevLoss
from solver_teacher.losses.statistics import energy_spectrum

_sobolev_h1 = SobolevLoss(order=1, weight=1.0)

# The FFT-based metrics receive whole rollouts with time folded into the batch
# axis, which can exceed GPU memory for large 3D grids. Larger inputs are
# processed in chunks; both metrics reduce to per-sample means, so chunking is
# exact.
_FFT_CHUNK_BYTES = 1 << 30  # ~1 GiB of complex64 per chunk
_COMPLEX_BYTES = 8


def _fft_chunk(sample: torch.Tensor) -> int:
    """How many leading-dim states to FFT at once, given one state's shape."""
    per_state = sample[0].numel() * _COMPLEX_BYTES
    return max(1, _FFT_CHUNK_BYTES // max(1, per_state))


def rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Root Mean Squared Error, averaged over spatial dims and channels.

    Args:
        pred, target: ``[B, C, *spatial]`` or ``[B, T, C, *spatial]``.

    Returns:
        Scalar RMSE.
    """
    return torch.sqrt(F.mse_loss(pred, target))


def sobolev_h1_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """H^1 Sobolev error via Fourier space (Parseval).

    Delegates to :class:`~solver_teacher.losses.sobolev.SobolevLoss` (order=1)
    and returns the square root for a proper norm.  Supports 2D and 3D inputs.

    Args:
        pred, target: ``[B, C, *spatial]`` (2D or 3D).

    Returns:
        Scalar Sobolev H^1 error.
    """
    # SobolevLoss returns the squared norm; take the square root.
    n = pred.shape[0]
    chunk = _fft_chunk(pred)
    if n <= chunk:
        return torch.sqrt(_sobolev_h1(pred=pred, target=target)["sobolev"])

    total = None
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        part = _sobolev_h1(pred=pred[start:stop], target=target[start:stop])
        weighted = part["sobolev"] * (stop - start)
        total = weighted if total is None else total + weighted
    return torch.sqrt(total / n)


def energy_spectrum_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Relative error in the normalized, radially binned energy spectrum.

    Delegates to :func:`~solver_teacher.losses.statistics.energy_spectrum`
    for vectorized, cached radial binning.  Supports 2D and 3D inputs.

    Args:
        pred, target: ``[B, C, *spatial]`` (2D or 3D).

    Returns:
        Relative L2 error between batch-averaged spectra (scalar).
    """
    n = pred.shape[0]
    chunk = _fft_chunk(pred)
    if n <= chunk:
        spec_pred = energy_spectrum(pred).mean(dim=0)  # [n_bins]
        spec_target = energy_spectrum(target).mean(dim=0)  # [n_bins]
    else:
        # Accumulate spectra (not per-chunk errors) to keep the batch mean exact.
        sum_pred = sum_target = None
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            sp = energy_spectrum(pred[start:stop]).sum(dim=0)
            st = energy_spectrum(target[start:stop]).sum(dim=0)
            sum_pred = sp if sum_pred is None else sum_pred + sp
            sum_target = st if sum_target is None else sum_target + st
        spec_pred = sum_pred / n
        spec_target = sum_target / n
    denom = spec_target.norm() + 1e-8
    return (spec_pred - spec_target).norm() / denom


def per_step_rmse(
    pred_traj: torch.Tensor,
    target_traj: torch.Tensor,
) -> torch.Tensor:
    """Per-step RMSE along the time dimension.

    Args:
        pred_traj: ``[B, T, C, *spatial]`` predicted trajectory (2D or 3D).
        target_traj: ``[B, T, C, *spatial]`` reference trajectory.

    Returns:
        ``[T]`` — RMSE at each time step, averaged over B, C, and spatial dims.
    """
    # Average over batch (0) and all channel+spatial dims (2, 3, ..., ndim-1)
    reduce_dims = (0,) + tuple(range(2, pred_traj.ndim))
    mse_per_step = ((pred_traj - target_traj) ** 2).mean(dim=reduce_dims)  # [T]
    return torch.sqrt(mse_per_step)


def per_step_mse(
    pred_traj: torch.Tensor,
    target_traj: torch.Tensor,
) -> torch.Tensor:
    """Per-step MSE along the time dimension.

    Args:
        pred_traj: ``[B, T, C, *spatial]`` predicted trajectory (2D or 3D).
        target_traj: ``[B, T, C, *spatial]`` reference trajectory.

    Returns:
        ``[T]`` — MSE at each time step, averaged over B, C, and spatial dims.
    """
    reduce_dims = (0,) + tuple(range(2, pred_traj.ndim))
    return ((pred_traj - target_traj) ** 2).mean(dim=reduce_dims)  # [T]


def valid_prediction_time(
    pred_traj: torch.Tensor,
    target_traj: torch.Tensor,
    threshold: float = 0.5,
) -> float:
    """Valid Prediction Time — number of steps before RMSE exceeds threshold.

    Args:
        pred_traj: ``[B, T, C, *spatial]`` predicted trajectory.
        target_traj: ``[B, T, C, *spatial]`` reference trajectory.
        threshold: Normalized RMSE threshold for declaring divergence.

    Returns:
        Average VPT across the batch (float).
    """
    B, T = pred_traj.shape[:2]
    # Per-step normalized RMSE — average over channel + spatial dims
    spatial_dims = tuple(
        range(2, pred_traj.ndim)
    )  # (2, 3, 4) for 2D; (2, 3, 4, 5) for 3D
    diff = (pred_traj - target_traj) ** 2
    mse_per_step = diff.mean(dim=spatial_dims)  # [B, T]
    target_var = target_traj.var(dim=spatial_dims).clamp(min=1e-8)  # [B, T]
    nrmse = torch.sqrt(mse_per_step / target_var)  # [B, T]

    # Find first step exceeding threshold for each sample
    vpts = []
    for b in range(B):
        exceeded = (nrmse[b] > threshold).nonzero(as_tuple=True)[0]
        if len(exceeded) == 0:
            vpts.append(float(T))
        else:
            vpts.append(float(exceeded[0].item()))
    return sum(vpts) / len(vpts)
