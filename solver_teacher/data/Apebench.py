"""Temporal windows from NPY PDE trajectories."""

import os
from typing import Optional
import numpy as np
import torch
from torch.utils.data import Dataset


class TrajectorySliceDataset(Dataset):
    """
    PyTorch Dataset for trajectory data with temporal slicing.
    Each sample consists of an initial state and a sequence of future states.
    Data is kept on CPU to avoid CUDA issues with DataLoader workers.
    """

    def __init__(
        self,
        data_path: Optional[str] = None,
        data: Optional[torch.Tensor] = None,
        unroll_steps: int = 5,
        device: str = "cpu",
        pad_channels: int = 0,
    ):
        """
        Args:
            data_path (str, optional): Path to the .npy file containing training data.
            data (torch.Tensor, optional): Pre-loaded data tensor.
            unroll_steps (int): The number of steps to unroll during training.
            device (str): Device to load data on ('cpu' or 'cuda') - kept for compatibility but data stays on CPU.
            pad_channels (int): If > 0 and data has fewer channels, zero-pad to this count.
        """
        if data is not None:
            train_data = data.float()
        elif data_path is not None:
            if not os.path.exists(data_path):
                raise FileNotFoundError(
                    f"Training data not found at {data_path}. "
                    "Run sat-download-data or sat-generate first."
                )
            train_data = torch.from_numpy(np.load(data_path)).float()
        else:
            raise ValueError("Either data_path or data must be provided.")

        # 2D: [N, T, C, H, W]; 3D: [N, T, C, D, H, W]
        ndim = train_data.ndim
        if ndim == 5:
            num_samples, traj_len, C = train_data.shape[:3]
            spatial_shape = train_data.shape[3:]  # (H, W)
        elif ndim == 6:
            num_samples, traj_len, C = train_data.shape[:3]
            spatial_shape = train_data.shape[3:]  # (D, H, W)
        else:
            raise ValueError(
                f"Expected 5D [N,T,C,H,W] or 6D [N,T,C,D,H,W] data, got {ndim}D shape {train_data.shape}"
            )

        # Zero-pad channels up to the model's channel count if requested.
        if pad_channels > 0 and C < pad_channels:
            pad_shape = (num_samples, traj_len, pad_channels - C) + spatial_shape
            pad = torch.zeros(pad_shape)
            train_data = torch.cat([train_data, pad], dim=2)

        self.unroll_steps = unroll_steps
        self.data = train_data.cpu()
        self.device = device
        self.num_windows_per_traj = traj_len - self.unroll_steps
        self.total_windows = num_samples * self.num_windows_per_traj

    def __len__(self):
        return self.total_windows

    def __getitem__(self, idx):
        traj_idx = idx // self.num_windows_per_traj
        start_step = idx % self.num_windows_per_traj

        # Initial state plus the next `unroll_steps` states: [S + 1, C, *spatial]
        traj_slice = self.data[
            traj_idx, start_step : start_step + self.unroll_steps + 1
        ]
        initial_state = traj_slice[0]
        reference_rollout = traj_slice[1:]
        return initial_state, reference_rollout
