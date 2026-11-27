"""Weighted local MSE/Sobolev objectives for SaT-0 and the SFT warm-up."""

from torch import nn
from .mse import MSECorrectionLoss
from .sobolev import SobolevLoss

LOSS_REGISTRY = {"mse": MSECorrectionLoss, "sobolev": SobolevLoss}
PER_STEP_LOSSES = {"mse", "sobolev"}


class CompositeLoss(nn.Module):
    _CHANNEL_WEIGHTED = {"mse", "sobolev"}

    def __init__(self, loss_config, channel_weights=None):
        super().__init__()
        self.step_components = nn.ModuleDict()
        for name, params in loss_config.items():
            if name not in LOSS_REGISTRY:
                raise ValueError(
                    f"Unknown loss {name!r}; available: {sorted(LOSS_REGISTRY)}"
                )
            params = dict(params)
            if params.get("weight", 0) <= 0:
                continue
            if channel_weights is not None:
                if name not in self._CHANNEL_WEIGHTED:
                    raise ValueError(
                        f"The per-step loss {name!r} does not support channel_weights"
                    )
                params.setdefault("channel_weights", channel_weights)
            self.step_components[name] = LOSS_REGISTRY[name](**params)
        if not self.step_components:
            raise ValueError("At least one MSE/Sobolev loss must have positive weight")

    def forward(self, pred, target, **kwargs):
        values = {}
        total = pred.new_zeros(())
        for component in self.step_components.values():
            for name, value in component(pred=pred, target=target, **kwargs).items():
                values[name] = value
                total = total + value
        values["total"] = total
        return values


def build_loss(config):
    return CompositeLoss(
        config.loss_config, channel_weights=config.loss_channel_weights
    )
