"""Replay buffer — stores (state, target) pairs from past rollouts.

Mixes the current rollout with data from earlier rollouts during SaT training.
Off by default and not used in the paper.
Implements a circular buffer with uniform random sampling.
"""

from __future__ import annotations

import torch
from typing import Tuple


class ReplayBuffer:
    """Circular replay buffer of student-visited states and solver targets.

    Parameters
    ----------
    max_size : int
        Maximum number of (state, target) pairs to store.
    """

    def __init__(self, max_size: int = 50000):
        self.max_size = max_size
        self._states: list[torch.Tensor] = []
        self._targets: list[torch.Tensor] = []
        self._idx = 0
        self._full = False

    @property
    def size(self) -> int:
        return self.max_size if self._full else self._idx

    def add(self, states: torch.Tensor, targets: torch.Tensor) -> None:
        """Add a batch of (state, target) pairs.

        Args:
            states: ``[B, C, *spatial]`` student states.
            targets: ``[B, C, *spatial]`` solver correction targets.

        Pairs containing NaN or Inf are skipped.
        """
        # Detach and move to CPU to save GPU memory
        states = states.detach().cpu()
        targets = targets.detach().cpu()

        for i in range(states.shape[0]):
            # Skip NaN/Inf entries
            if not (
                torch.isfinite(states[i]).all() and torch.isfinite(targets[i]).all()
            ):
                continue
            if self._idx < self.max_size and not self._full:
                self._states.append(states[i])
                self._targets.append(targets[i])
            else:
                write_idx = self._idx % self.max_size
                self._states[write_idx] = states[i]
                self._targets[write_idx] = targets[i]
                if not self._full:
                    self._full = True
            self._idx += 1

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample a random batch from the buffer.

        Args:
            batch_size: Number of pairs to sample.

        Returns:
            (states, targets) each of shape ``[batch_size, C, *spatial]``.
        """
        n = self.size
        if n == 0:
            raise RuntimeError("Cannot sample from empty buffer")
        indices = torch.randint(0, n, (min(batch_size, n),))
        states = torch.stack([self._states[i] for i in indices])
        targets = torch.stack([self._targets[i] for i in indices])
        return states, targets

    def clear(self) -> None:
        self._states.clear()
        self._targets.clear()
        self._idx = 0
        self._full = False
