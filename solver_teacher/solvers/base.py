"""PDESolver — Protocol for numerical PDE solvers (teacher).

All solver wrappers implement this interface so that SaTTrainer
can call them uniformly for computing correction targets.

Key concept — **macro dt**
--------------------------
The solver advances the PDE by one *macro* time step ``Δt`` per call to
:meth:`step`.  Internally it may sub-step (``Δt / N_sub``), but the caller
only sees the result after the full macro step.  The macro dt **must match
the temporal stride that the student FM was trained on**; otherwise the
solver's correction targets correspond to a different physical time horizon
than what the model predicts.  Concrete wrappers expose :attr:`macro_dt`
so that the trainer can validate this alignment at init time.
"""

from __future__ import annotations

import abc
from typing import Optional, Dict, Any, List

import torch


class PDESolver(abc.ABC):
    """Abstract base for PDE solver wrappers.

    Solvers operate on **single samples** ``[C, *spatial]`` by default.
    ``step_batch`` provides a batched interface.
    ``multi_step_chain_batch`` extends this to multi-step chains with
    reduced bridge overhead — subclasses override for efficiency.
    """

    @abc.abstractmethod
    def step(self, u: torch.Tensor, dt: Optional[float] = None) -> torch.Tensor:
        """Advance the PDE solution by one macro time step.

        Args:
            u: State tensor ``[C, *spatial_dims]`` (single sample, no batch dim).
            dt: Ignored for fixed-dt solvers (e.g. Exponax ETDRK steppers
                whose dt is baked in at construction).  Reserved for future
                adaptive-dt solvers.

        Returns:
            Next state ``[C, *spatial_dims]``.
        """
        ...

    def step_batch(self, u: torch.Tensor, dt: Optional[float] = None) -> torch.Tensor:
        """Batched version of :meth:`step`.

        Args:
            u: ``[B, C, *spatial_dims]``.
            dt: Time step (see :meth:`step`).

        Returns:
            ``[B, C, *spatial_dims]``.
        """
        return torch.stack([self.step(u[i], dt) for i in range(u.shape[0])])

    @property
    def projects_model_inputs(self) -> bool:
        """Whether student states are projected before they enter this solver.

        A student state may violate a constraint the solver relies on. A solver that
        needs it returns True here and implements :meth:`project_model_input_batch`.
        The trainer applies the projection to student states only (``k > 0``), not to
        initial states from the dataset and not to the solver's own outputs. The
        Exponax teacher does not use it.
        """
        return False

    def project_model_input_batch(self, u: torch.Tensor) -> torch.Tensor:
        """Project student states before solving; the default returns them unchanged.

        Implementations keep shape, dtype and device and do not advance time.
        """
        return u

    @property
    def macro_dt(self) -> float:
        """The macro time step ``Δt`` that each call to :meth:`step` advances.

        This is the *physical* time elapsed per model prediction step and
        **must** equal the temporal stride of the training data so that the
        solver's correction targets are compatible with the FM's learned
        operator.  The trainer will read this at init to validate alignment.

        Subclasses that do not override this return ``1.0`` (dimensionless).
        """
        return 1.0

    @property
    def is_adaptive(self) -> bool:
        return False

    @property
    def supports_batch(self) -> bool:
        return False

    @property
    def preferred_device(self) -> str:
        return "cpu"

    def multi_step_chain_batch(
        self,
        u: torch.Tensor,
        num_steps: int,
        dt: Optional[float] = None,
    ) -> List[torch.Tensor]:
        """Compute a chained multi-step solver rollout.

        Returns ``[S¹(u), S²(u), ..., S^{num_steps}(u)]`` where each entry
        is ``[B, C, *spatial]``.

        The default implementation loops :meth:`step` per sample per depth.
        Subclasses should override for efficiency (e.g. fused JAX chains).

        Args:
            u: Batch of states ``[B, C, *spatial]``.
            num_steps: Number of chained solver steps.
            dt: Time step (forwarded to :meth:`step`).

        Returns:
            List of ``num_steps`` tensors, each ``[B, C, *spatial]``.
        """
        B = u.shape[0]
        results: List[torch.Tensor] = []
        current = u.detach()
        for _ in range(num_steps):
            if hasattr(self, "step_batch") and self.supports_batch:
                current = self.step_batch(current, dt)
            else:
                current = torch.stack([self.step(current[i], dt) for i in range(B)])
            results.append(current.detach())
        return results

    def solver_info(self) -> Dict[str, Any]:
        """Return a dict of solver metadata for logging / config dumps."""
        return {}
