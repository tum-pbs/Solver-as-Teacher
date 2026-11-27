"""Small periodic CNN used by the tests."""

import torch.nn as nn
from .base import PDEFoundationModel


class SmallCNN(PDEFoundationModel):
    def __init__(self, channels=1, hidden=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 3, padding=1, padding_mode="circular"),
        )

    def forward(self, u):
        return u + self.net(u)

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        import torch
        from pathlib import Path

        model = cls(**kwargs)
        if path:
            candidate = Path(path)
            if candidate.is_dir():
                candidate = candidate / "model.pt"
            model.load_state_dict(
                torch.load(candidate, map_location="cpu", weights_only=True)
            )
        return model

    @classmethod
    def from_config(cls, config):
        return cls.from_pretrained(
            config.model_checkpoint,
            channels=config.model_config.get("in_channels", 1),
            hidden=config.model_config.get("hidden", 8),
        )
