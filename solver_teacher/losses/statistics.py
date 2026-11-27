"""Radially binned energy spectrum used by the evaluation metrics.

Supports 2D ``[B, C, H, W]`` and 3D ``[B, C, H, W, D]`` inputs and is
differentiable via autograd.
"""

from __future__ import annotations

import torch

_spectrum_cache: dict[tuple, dict[str, torch.Tensor]] = {}


def _spatial_dims(u: torch.Tensor) -> int:
    """Return the number of spatial dimensions (2 or 3)."""
    ndim = u.ndim - 2  # subtract batch + channel
    if ndim not in (2, 3):
        raise ValueError(
            f"Expected 4-D (2D) or 5-D (3D) input, got {u.ndim}-D tensor "
            f"with shape {u.shape}"
        )
    return ndim


def energy_spectrum(u: torch.Tensor, n_bins: int | None = None) -> torch.Tensor:
    """Radially binned energy spectrum, normalized to sum one (2D or 3D, auto-detected).

    1. Take the power of every Fourier mode, summed over channels.
    2. Sort the modes into radial bins by the magnitude of their frequency.
    3. Energy of a bin = half of the summed power of its modes.
    4. Divide by the total energy, so only the shape of the spectrum remains.

    Args:
        u: ``[B, C, *spatial]`` — spatial field.
            2D: ``[B, C, H, W]``;  3D: ``[B, C, H, W, D]``.
        n_bins: Number of radial bins.
            Default: ``min(spatial_sizes) // 2``.

    Returns:
        ``[B, n_bins]`` — normalized spectrum per sample (sums to one).
    """
    ndim = _spatial_dims(u)
    spatial = u.shape[2:]  # (H, W) or (H, W, D)

    if n_bins is None:
        n_bins = min(spatial) // 2

    cache_key = (*spatial, n_bins, u.device)
    if cache_key not in _spectrum_cache:
        freq_1d = [torch.fft.fftfreq(s, device=u.device) for s in spatial]
        grids = torch.meshgrid(*freq_1d, indexing="ij")  # each [*spatial]
        k_mag = torch.sqrt(sum(g**2 for g in grids))  # [*spatial]

        k_max = k_mag.max()
        bin_indices = torch.clamp(
            (k_mag / (k_max + 1e-8) * n_bins).long(), 0, n_bins - 1
        )  # [*spatial]
        _spectrum_cache[cache_key] = {"bin_indices": bin_indices}

    bin_indices = _spectrum_cache[cache_key]["bin_indices"]  # [*spatial]

    u_fft = torch.fft.fftn(u, dim=list(range(2, 2 + ndim)))  # complex
    power = u_fft.real**2 + u_fft.imag**2  # [B, C, *spatial]
    power = power.sum(dim=1)  # [B, *spatial]  sum over channels

    B = u.shape[0]
    power_flat = power.reshape(B, -1)  # [B, prod(spatial)]
    idx = bin_indices.reshape(1, -1).expand(B, -1)  # [B, prod(spatial)]

    spectrum = torch.zeros(B, n_bins, device=u.device, dtype=u.dtype)
    spectrum.scatter_add_(1, idx, power_flat)

    spectrum = 0.5 * spectrum
    # Normalize to unit total energy so spectra compare shape, not amplitude.
    total_energy = spectrum.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return spectrum / total_energy  # [B, n_bins]
