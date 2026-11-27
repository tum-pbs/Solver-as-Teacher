"""SolverPool: parallel multi-branch solver dispatch.

Distributes independent solver branches across ``N`` worker threads,
each with its own solver instance.  JAX releases the GIL during
JIT-compiled execution, so the workers run in parallel.

Intended for ``solver_platform: cpu`` with several ``solver_workers``: the solver then
runs on CPU threads and leaves the GPU to the network. Not used in the paper.

Uses :class:`BranchScheduler` from :mod:`scheduler` for LPT scheduling.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional

import torch

from .base import PDESolver
from .scheduler import BranchScheduler

logger = logging.getLogger(__name__)


class SolverPool:
    """Pool of solver instances for concurrent multi-branch computation.

    Parameters
    ----------
    solver_factory : callable
        Zero-arg callable that returns a fresh ``PDESolver`` instance.
    num_workers : int
        Number of concurrent workers (each gets its own solver).
    """

    def __init__(
        self,
        solver_factory: Callable[[], PDESolver],
        num_workers: int = 4,
    ):
        self.num_workers = num_workers
        self.solvers = [solver_factory() for _ in range(num_workers)]
        self._executor = ThreadPoolExecutor(max_workers=num_workers)
        self._scheduler = BranchScheduler(
            W_max=num_workers,
            adaptive_workers=True,
        )
        logger.info(f"SolverPool: {num_workers} workers created")

    def compute_all_branches(
        self,
        states: List[torch.Tensor],
        K: int,
        m_max: int,
        strategy: str = "truncate",
        dt: Optional[float] = None,
    ) -> Dict[int, List[torch.Tensor]]:
        """Compute all solver branches in parallel.

        Uses LPT scheduling to balance work across workers, then dispatches
        each worker's assigned branches concurrently.

        Args:
            states: List of K+1 tensors from rollout.
            K: Rollout horizon.
            m_max: Max chain length.
            strategy: "truncate" or "fixed".
            dt: Time step (forwarded to solver).

        Returns:
            ``{k: [S¹(û_k), ..., S^{m_k}(û_k)]}`` — same format as
            ``_compute_multistep_targets``.
        """
        schedule = self._scheduler.get_schedule(K, m_max, strategy)

        if schedule.active_workers == 0:
            return {k: [] for k in range(K)}

        # Dispatch workers concurrently
        futures = {}
        for wp in schedule.worker_plans:
            if not wp.groups:
                continue
            solver = self.solvers[wp.worker_id]
            futures[wp.worker_id] = self._executor.submit(
                self._worker_fn,
                solver,
                states,
                wp.groups,
                dt,
            )

        # Collect results
        solver_targets: Dict[int, List[torch.Tensor]] = {k: [] for k in range(K)}
        for w, future in futures.items():
            worker_results = future.result()
            for k, targets in worker_results.items():
                solver_targets[k] = targets

        return solver_targets

    @staticmethod
    def _worker_fn(
        solver: PDESolver,
        states: List[torch.Tensor],
        groups: Dict[int, List[int]],
        dt: Optional[float],
    ) -> Dict[int, List[torch.Tensor]]:
        """Execute one worker's assigned branches.

        For each group (same chain length), calls ``multi_step_chain_batch``
        on a mega-batch of all branches in the group.
        """
        results: Dict[int, List[torch.Tensor]] = {}
        for chain_length, branch_keys in groups.items():
            B = states[branch_keys[0]].shape[0]
            # Mega-batch: concatenate all branches in this group
            mega_batch = torch.cat(
                [states[k].detach() for k in branch_keys], dim=0
            )  # [len(branch_keys) * B, C, *spatial]

            # One multi_step_chain_batch call
            chain_results = solver.multi_step_chain_batch(
                mega_batch,
                chain_length,
                dt=dt,
            )
            # chain_results: list of chain_length tensors, each [N*B, C, *spatial]

            # Split back by branch
            for j, step_result in enumerate(chain_results):
                chunks = step_result.split(B, dim=0)
                for i, k in enumerate(branch_keys):
                    if k not in results:
                        results[k] = []
                    results[k].append(chunks[i].detach())

        return results

    def shutdown(self):
        """Shut down the thread pool."""
        self._executor.shutdown(wait=True)
