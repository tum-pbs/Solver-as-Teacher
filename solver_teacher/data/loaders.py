"""NPY trajectory loading shared by training and evaluation."""

from pathlib import Path
import numpy as np
import torch
from .Apebench import TrajectorySliceDataset


def _check_format(path):
    if Path(path).suffix != ".npy":
        raise ValueError(f"Expected NPY trajectories, got {path!r}")


def build_trajectory_dataset(path, unroll_steps=1, pad_channels=0):
    _check_format(path)
    if unroll_steps < 1:
        raise ValueError("unroll_steps must be positive")
    return TrajectorySliceDataset(
        data_path=path, unroll_steps=unroll_steps, pad_channels=pad_channels
    )


def load_eval_tensor(path):
    _check_format(path)
    data = np.load(path, allow_pickle=False)
    if data.ndim not in (5, 6) or data.shape[1] < 2:
        raise ValueError(
            f"Expected [N,T,C,H,W] or [N,T,C,D,H,W] with T>=2, got {data.shape}"
        )
    return torch.from_numpy(data).float()
