"""P3D foundation model wrapper.

Wraps the P3D architecture (https://github.com/tum-pbs/pde-transformer) into the
``PDEFoundationModel`` protocol.

Key design choices
------------------
* **Direct prediction:** P3D predicts u(t+1) directly (no residual connection).
  The pretrained model is a deterministic single-step predictor in the
  ``ape3d`` (APEBench-3D) regime.

* **3D native:** P3D operates on ``[B, C, D, H, W]`` tensors natively.
  No dimension squeezing/padding is needed.

* **WrapperModel3D:** The actual model is ``WrapperModel3D`` (from vendored
  source), which combines a convolutional encoder/decoder (U-Net style) with
  a P3DBackbone (windowed 3D transformer). Factory functions (``P3D_S``,
  ``P3D_B``, etc.) construct the full model.

* **Channel adaptation:** P3D-S was pretrained with 3 in/3 out channels.
  When the target task has fewer channels, the pretrained weights of the
  encoder's ``feature_embed`` and decoder's ``decompress`` convolutions are
  sliced to fit. Under LoRA these layers stay trainable and are saved to
  ``extra_trainable.safetensors``.

* **LoRA targets:** The attention ``qkv`` projections in ``P3DBlock`` are
  the primary LoRA targets.

* **Checkpoint format:** PyTorch Lightning format —
  ``ckpt["state_dict"]`` with ``model.`` prefix on all keys.

* **Class/timestep conditioning:** P3D accepts timestep, class_labels, and
  pde_parameters. For single-step prediction all of them are zero
  (same as the pretrained ``ape3d`` setup with ``drop_class_labels=True``).
"""

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .base import PDEFoundationModel

logger = logging.getLogger(__name__)

# model_type -> (factory name, pretrained channel count)
_P3D_SIZE_MAP = {
    "P3D-S": ("P3D_S", 3),
    "P3D-B": ("P3D_B", 3),
    "P3D-L": ("P3D_L", 3),
    "P3D-XL": ("P3D_XL", 3),
}


def _get_p3d_factory(model_type: str = "P3D-S"):
    """Import the P3D factory function from vendored source."""
    from solver_teacher._vendor.models.p3d.p3d import P3D_S, P3D_B, P3D_L, P3D_XL

    factories = {
        "P3D_S": P3D_S,
        "P3D-S": P3D_S,
        "P3D_B": P3D_B,
        "P3D-B": P3D_B,
        "P3D_L": P3D_L,
        "P3D-L": P3D_L,
        "P3D_XL": P3D_XL,
        "P3D-XL": P3D_XL,
    }
    if model_type not in factories:
        raise ValueError(
            f"Unknown P3D model_type '{model_type}'. "
            f"Available: {list(_P3D_SIZE_MAP.keys())}"
        )
    return factories[model_type]


def _build_p3d_model(
    model_type: str = "P3D-S",
    in_channels: int = 3,
    out_channels: int = 3,
    periodic: bool = False,
    **kwargs,
) -> nn.Module:
    """Build a P3D WrapperModel3D instance."""
    factory = _get_p3d_factory(model_type)
    model = factory(
        channel_size=in_channels,
        channel_size_out=out_channels,
        drop_class_labels=True,
        periodic=periodic,
        **kwargs,
    )
    return model


class P3DWrapper(PDEFoundationModel):
    """Wraps P3D into the PDEFoundationModel protocol.

    P3D is a 3D-native hybrid CNN-Transformer for PDE surrogate modeling.
    Input/output shape: ``[B, C, D, H, W]``.
    """

    # Channel-adapted layers that must stay trainable under LoRA; LoRA on qkv
    # alone would leave them frozen.
    UNFREEZE_AFTER_LORA = [
        "encoder.feature_embed",
        "decoder.decompress",
    ]

    def __init__(
        self,
        backbone: nn.Module,
        in_channels: int = 3,
        out_channels: int = 3,
        pretrained_channels: int = 3,
    ):
        super().__init__()
        self.backbone = backbone
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._pretrained_channels = pretrained_channels

    def _min_spatial_size(self) -> int:
        """Compute the minimum spatial resolution for this P3D architecture.

        P3D has:
        - Conv encoder: ``num_downsampling_layers`` stride-2 convolutions
        - P3DBackbone: ``num_encoder_layers`` stride-2 Downsample blocks
        - Window attention at latent level with ``window_size``

        Minimum: window_size * 2^(num_downsampling + num_backbone_enc)
        """
        bb = self.backbone
        n_conv_ds = bb.num_downsampling_layers
        impl = bb.model_impl
        n_backbone_ds = impl.num_encoder_layers
        ws = impl.latent.window_size
        return ws * (2 ** (n_conv_ds + n_backbone_ds))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Single-step prediction with automatic resolution adaptation.

        P3D uses windowed 3D attention; if the input spatial resolution is
        too small, the latent representation becomes smaller than the window
        size, breaking the attention mechanism.

        Smaller inputs are circularly padded to the minimum viable resolution
        and the output is cropped back, which avoids the checkerboard
        artifacts of interpolation at window boundaries.

        Args:
            u: ``[B, C, D, H, W]`` input state (3D).

        Returns:
            ``[B, C, D, H, W]`` predicted next state.
        """
        import torch.nn.functional as F

        if u.ndim != 5:
            raise ValueError(
                f"P3D expects 5D input [B, C, D, H, W], got {u.ndim}D: {u.shape}"
            )

        orig_spatial = u.shape[2:]  # (D, H, W)
        min_size = self._min_spatial_size()

        need_pad = any(s < min_size for s in orig_spatial)
        if need_pad:
            pad_d = max(0, min_size - orig_spatial[0])
            pad_h = max(0, min_size - orig_spatial[1])
            pad_w = max(0, min_size - orig_spatial[2])

            # F.pad order: (W_left, W_right, H_top, H_bottom, D_front, D_back)
            pad_spec = (
                pad_w // 2,
                pad_w - pad_w // 2,
                pad_h // 2,
                pad_h - pad_h // 2,
                pad_d // 2,
                pad_d - pad_d // 2,
            )
            u = F.pad(u, pad_spec, mode="circular")

        out = self.backbone(u)

        if hasattr(out, "sample"):
            out = out.sample

        if need_pad:
            d_start = pad_d // 2
            h_start = pad_h // 2
            w_start = pad_w // 2
            out = out[
                :,
                :,
                d_start : d_start + orig_spatial[0],
                h_start : h_start + orig_spatial[1],
                w_start : w_start + orig_spatial[2],
            ]

        return out[:, : self._out_channels]

    def rollout(self, u0: torch.Tensor, steps: int) -> torch.Tensor:
        """Autoregressive rollout.

        Args:
            u0: Initial state ``[B, C, D, H, W]``.
            steps: Number of prediction steps.

        Returns:
            ``[B, steps, C, D, H, W]`` trajectory.
        """
        trajectory = []
        u = u0
        for _ in range(steps):
            u = self.forward(u)
            trajectory.append(u)
        return torch.stack(trajectory, dim=1)

    @classmethod
    def from_pretrained(
        cls,
        path: str,
        model_type: str = "P3D-S",
        model_config: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> "P3DWrapper":
        """Load P3D from a checkpoint.

        Args:
            path: Path to ``.ckpt`` file or directory containing one.
            model_type: Architecture size (P3D-S, P3D-B, P3D-L, P3D-XL).
            model_config: Override construction parameters (in_channels,
                out_channels, periodic, etc.).

        Returns:
            Initialized P3DWrapper instance.
        """
        mc = dict(model_config or {})

        in_channels = mc.pop("in_channels", 3)
        out_channels = mc.pop("out_channels", 3)
        periodic = mc.pop("periodic", False)

        # Drop task-level keys that the P3D factories do not accept.
        _P3D_VALID_KWARGS = {
            "partition_size",
            "mending",
            "shift",
            "window_size",
            "skip_connections_active",
        }
        mc = {k: v for k, v in mc.items() if k in _P3D_VALID_KWARGS}

        _, pretrained_ch = _P3D_SIZE_MAP.get(model_type, ("P3D_S", 3))
        backbone = _build_p3d_model(
            model_type=model_type,
            in_channels=in_channels,
            out_channels=out_channels,
            periodic=periodic,
            **mc,
        )

        path = str(path or "")

        if not path or path in ("None", "null", "DOES_NOT_EXIST", ""):
            logger.info(
                "No P3D checkpoint provided; using randomly initialized weights."
            )
            return cls(backbone, in_channels, out_channels, pretrained_ch)

        if os.path.isdir(path):
            # A LoRA checkpoint directory holds only adapters; load the base model.
            adapter_file = os.path.join(path, "adapter_model.safetensors")
            if os.path.exists(adapter_file):
                pretrained_base = os.path.join(
                    "Weights", "pretrained", "p3d", model_type
                )
                logger.info(
                    f"P3D checkpoint '{path}' is a LoRA checkpoint. "
                    f"Loading base model from '{pretrained_base}' first."
                )
                path = pretrained_base

            candidates = [
                os.path.join(path, f) for f in os.listdir(path) if f.endswith(".ckpt")
            ] + [
                os.path.join(path, "model.pt"),
                os.path.join(path, "best_model.pt"),
            ]
            found = None
            for c in candidates:
                if os.path.exists(c):
                    found = c
                    break
            if found is None:
                raise FileNotFoundError(
                    f"No P3D weights found in '{path}'. Expected a .ckpt file."
                )
            path = found
            logger.info(f"Found P3D weights file: {path}")

        if not os.path.exists(path):
            raise FileNotFoundError(f"P3D checkpoint not found at '{path}'.")

        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        if isinstance(ckpt, dict):
            if "state_dict" in ckpt:
                sd = ckpt["state_dict"]
            elif "model" in ckpt:
                sd = ckpt["model"]
            else:
                sd = ckpt
        else:
            sd = ckpt

        # PyTorch Lightning checkpoints prefix keys with "model.".
        if any(k.startswith("model.") for k in sd):
            sd = OrderedDict((k.removeprefix("model."), v) for k, v in sd.items())
            logger.info("Stripped 'model.' prefix from P3D state dict")

        # Checkpoints saved from this wrapper prefix keys with "backbone.".
        if any(k.startswith("backbone.") for k in sd):
            sd = OrderedDict((k.removeprefix("backbone."), v) for k, v in sd.items())
            logger.info("Stripped 'backbone.' prefix from P3D state dict")

        # Slice channel-mismatched weights (e.g. pretrained 3ch -> task 2ch)
        # instead of re-initializing them.
        model_sd = backbone.state_dict()
        compatible_sd = OrderedDict()
        sliced = []

        for k, v in sd.items():
            if k not in model_sd:
                continue

            target_shape = model_sd[k].shape
            if v.shape == target_shape:
                compatible_sd[k] = v
            elif len(v.shape) == len(target_shape):
                slices = []
                can_slice = True
                for dim_v, dim_t in zip(v.shape, target_shape):
                    if dim_v == dim_t:
                        slices.append(slice(None))
                    elif dim_v > dim_t:
                        slices.append(slice(0, dim_t))
                    else:
                        can_slice = False
                        break

                if can_slice:
                    compatible_sd[k] = v[tuple(slices)].clone()
                    sliced.append(k)
                    logger.info(
                        f"  Sliced '{k}': {list(v.shape)} → {list(target_shape)}"
                    )
                else:
                    logger.warning(
                        f"  Cannot slice '{k}': pretrained={list(v.shape)} "
                        f"vs model={list(target_shape)} — using random init"
                    )

        if sliced:
            logger.info(
                f"Sliced {len(sliced)} channel-mismatched keys "
                f"(partial pretrained init): {sliced}"
            )

        missing, unexpected = backbone.load_state_dict(compatible_sd, strict=False)
        loaded = len(model_sd) - len(missing)

        if missing:
            logger.warning(
                f"Missing keys loading P3D checkpoint ({len(missing)}): "
                f"{missing[:10]}{'...' if len(missing) > 10 else ''}"
            )

        total_keys = len(model_sd)
        min_loaded = total_keys * 0.3
        if loaded < min_loaded:
            raise RuntimeError(
                f"P3D checkpoint '{path}' failed to load: "
                f"only {loaded}/{total_keys} keys loaded "
                f"(minimum {int(min_loaded)} required)."
            )

        logger.info(
            f"Loaded P3D from {path}: "
            f"{loaded}/{total_keys} keys matched, "
            f"{len(sliced)} channel-sliced"
        )

        return cls(backbone, in_channels, out_channels, pretrained_ch)

    @classmethod
    def from_config(cls, config) -> "P3DWrapper":
        """Create wrapper from SaTConfig."""
        mc = dict(config.model_config or {})
        return cls.from_pretrained(
            path=config.model_checkpoint or "",
            model_type=config.model_type,
            model_config=mc,
        )

    @property
    def num_channels(self) -> int:
        return self._in_channels

    @property
    def spatial_dims(self) -> int:
        return 3

    def model_info(self) -> Dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "in_channels": self._in_channels,
            "out_channels": self._out_channels,
            "pretrained_channels": self._pretrained_channels,
        }
