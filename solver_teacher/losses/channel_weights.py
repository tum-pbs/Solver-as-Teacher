"""Optional per-channel loss weights.

The weighted loss is the sum of weight * channel mean, divided by the number of
channels. All ones therefore gives the unweighted loss, and a weight of zero removes
that channel without changing the gradients of the others.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

__all__ = ["parse_channel_weights", "apply_channel_weights"]


def parse_channel_weights(
    channel_weights: Optional[Sequence[float]],
) -> Optional[torch.Tensor]:
    """Validate a channel-weight spec and return it as a 1-D float tensor.

    Args:
        channel_weights: Per-channel non-negative multipliers, or ``None`` for
            the unweighted behavior.

    Returns:
        A 1-D ``float32`` tensor, or ``None``.

    Raises:
        ValueError: if the spec is not a flat sequence of non-negative numbers
            with at least one positive entry.
    """
    if channel_weights is None:
        return None

    if isinstance(channel_weights, torch.Tensor):
        weights = channel_weights.detach().float().clone()
    else:
        try:
            weights = torch.as_tensor(list(channel_weights), dtype=torch.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"channel_weights must be a sequence of numbers, got "
                f"{channel_weights!r}"
            ) from exc

    if weights.ndim != 1 or weights.numel() == 0:
        raise ValueError(
            f"channel_weights must be a non-empty 1-D sequence, got shape "
            f"{tuple(weights.shape)}"
        )
    if not torch.isfinite(weights).all():
        raise ValueError(f"channel_weights must be finite, got {channel_weights!r}")
    if (weights < 0).any():
        raise ValueError(
            f"channel_weights must be non-negative, got {channel_weights!r}"
        )
    if float(weights.sum()) <= 0.0:
        raise ValueError(
            f"channel_weights must have at least one positive entry, got "
            f"{channel_weights!r}"
        )
    return weights


def apply_channel_weights(
    per_element: torch.Tensor,
    weights: Optional[torch.Tensor],
) -> torch.Tensor:
    """Reduce a ``[B, C, *spatial]`` error tensor to a scalar.

    With ``weights=None`` this is ``per_element.mean()``. Otherwise it is the
    weighted mean described at the top of this file.

    Args:
        per_element: Non-negative per-element error, ``[B, C, *spatial]``.
        weights: 1-D tensor of length ``C``, or ``None``.

    Returns:
        Scalar tensor.

    Raises:
        ValueError: if ``weights`` length disagrees with the channel axis.
    """
    if weights is None:
        return per_element.mean()

    num_channels = per_element.shape[1]
    if weights.numel() != num_channels:
        raise ValueError(
            f"channel_weights has {weights.numel()} entries but the tensor has "
            f"{num_channels} channels. These must match: the weights index the "
            f"state's channel axis (e.g. [vx, vy, vz] for KF3D)."
        )

    reduce_dims = [0] + list(range(2, per_element.ndim))
    # Accumulate in fp32 under half-precision autocast, like F.mse_loss.
    accum_dtype = (
        torch.float32
        if per_element.dtype in (torch.float16, torch.bfloat16)
        else per_element.dtype
    )
    per_channel = per_element.mean(dim=reduce_dims, dtype=accum_dtype)  # [C]
    w = weights.to(device=per_channel.device, dtype=per_channel.dtype)
    return (per_channel * w).sum() / num_channels
