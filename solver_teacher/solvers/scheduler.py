"""Branch scheduling for dispatching teacher solves to a solver pool.

Given K branches with chain lengths m_k and W workers, computes a partition with a
small makespan (the load of the busiest worker).

Usage::

    from solver_teacher.solvers.scheduler import (
        BranchScheduler,
        compute_dispatch_schedule,
    )

    scheduler = BranchScheduler(W_max=4)
    schedule  = scheduler.get_schedule(K=10, m_max=5, strategy="truncate")

    # schedule.worker_plans[w].groups = {chain_length: [branch_keys]}
    # schedule.makespan               = max load across workers
    # schedule.efficiency             = 100 * total_work / (makespan * active_workers), in %

The scheduler caches results keyed on (K, m_max, strategy), so repeated
calls during training (same K between curriculum ramps) are free.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkerPlan:
    """What a single solver-pool worker should execute.

    Attributes:
        worker_id:  Index of the pool worker (0-based).
        groups:     Mapping from chain length → list of branch indices.
                    Processed in descending order of chain length (longest first).
        total_load: Sum of m_k for all branches assigned to this worker.
    """

    worker_id: int
    groups: Dict[int, List[int]]  # {chain_length: [k, ...]}
    total_load: int

    @property
    def num_dispatches(self) -> int:
        """Number of separate vmap/scan XLA dispatches this worker must make."""
        return len(self.groups)

    @property
    def num_branches(self) -> int:
        return sum(len(ks) for ks in self.groups.values())


@dataclass(frozen=True)
class DispatchSchedule:
    """Complete schedule for all workers at a given (K, m_max) setting.

    Attributes:
        worker_plans:   Per-worker dispatch plans (length = active workers).
        active_workers: Number of workers actually used (may be < W_max).
        makespan:       Work units of the most-loaded worker.
        total_work:     Sum of all m_k across all branches.
        total_dispatches: Total XLA dispatches across all workers.
        efficiency:     Parallel efficiency in percent,
                        100 * total_work / (makespan * active_workers).
    """

    worker_plans: List[WorkerPlan]
    active_workers: int
    makespan: int
    total_work: int
    total_dispatches: int
    efficiency: float

    K: int = 0
    m_max: int = 0
    strategy: str = "truncate"

    def summary(self) -> str:
        lines = [
            f"DispatchSchedule(K={self.K}, m_max={self.m_max}, "
            f"strategy='{self.strategy}')",
            f"  Active workers: {self.active_workers}, "
            f"Makespan: {self.makespan}, "
            f"Total work: {self.total_work}, "
            f"Efficiency: {self.efficiency:.1f}%",
            f"  Total XLA dispatches: {self.total_dispatches}",
        ]
        for wp in self.worker_plans:
            branch_strs = []
            for m in sorted(wp.groups.keys(), reverse=True):
                ks = wp.groups[m]
                branch_strs.append(f"m={m}: k={ks}")
            lines.append(
                f"  W{wp.worker_id} (load={wp.total_load}, "
                f"dispatches={wp.num_dispatches}): {branch_strs}"
            )
        return "\n".join(lines)


def _compute_branch_lengths(
    K: int, m_max: int, strategy: str = "truncate"
) -> Dict[int, int]:
    """Return {k: m_k} for each active branch."""
    m_k: Dict[int, int] = {}
    for k in range(K):
        if strategy == "truncate":
            m = min(m_max, K - k)
        elif strategy == "fixed":
            m = m_max if (K - k) >= m_max else 0
        else:
            raise ValueError(f"Unknown strategy: {strategy!r}")
        if m > 0:
            m_k[k] = m
    return m_k


def _adaptive_worker_count(num_branches: int, W_max: int) -> int:
    """Choose the number of active workers.

    Heuristic: W* = min(W_max, ceil(num_branches / 2)).
    This gives about two or more branches per worker.
    """
    if num_branches <= 1:
        return 1
    return min(W_max, max(1, (num_branches + 1) // 2))


def compute_dispatch_schedule(
    K: int,
    m_max: int,
    W_max: int = 4,
    strategy: str = "truncate",
    adaptive_workers: bool = True,
) -> DispatchSchedule:
    """Assign branches to workers with a greedy heuristic.

    Algorithm: longest processing time first (LPT).

    1. Compute m_k for each branch.
    2. Optionally reduce active workers if K is small.
    3. Sort branches by m_k descending.
    4. Greedily assign each branch to the least-loaded worker.
    5. Within each worker, group branches by chain length for vmap+scan.

    Args:
        K:          Rollout horizon (number of branches = K, indexed 0..K-1).
        m_max:      Maximum solver chain length per branch.
        W_max:      Maximum number of pool workers.
        strategy:   ``"truncate"`` or ``"fixed"``.
        adaptive_workers: If True, reduce active workers when K is small.

    Returns:
        A :class:`DispatchSchedule` with per-worker plans.
    """
    # 1. Branch lengths
    m_k = _compute_branch_lengths(K, m_max, strategy)
    if not m_k:
        return DispatchSchedule(
            worker_plans=[],
            active_workers=0,
            makespan=0,
            total_work=0,
            total_dispatches=0,
            efficiency=0.0,
            K=K,
            m_max=m_max,
            strategy=strategy,
        )

    # 2. Active worker count
    W = _adaptive_worker_count(len(m_k), W_max) if adaptive_workers else W_max

    # 3. Sort by m_k descending (LPT)
    sorted_branches = sorted(m_k.items(), key=lambda x: -x[1])

    # 4. Greedy LPT assignment
    worker_load = [0] * W
    worker_branches: List[List[Tuple[int, int]]] = [[] for _ in range(W)]

    for k, m in sorted_branches:
        # Assign to least-loaded worker (tie-break: lowest index)
        w = min(range(W), key=lambda i: worker_load[i])
        worker_branches[w].append((k, m))
        worker_load[w] += m

    # 5. Group by chain length within each worker
    worker_plans: List[WorkerPlan] = []
    total_dispatches = 0
    for w in range(W):
        groups: Dict[int, List[int]] = {}
        for k, m in worker_branches[w]:
            groups.setdefault(m, []).append(k)
        # Sort groups by descending chain length (longest first)
        sorted_groups = dict(sorted(groups.items(), reverse=True))
        wp = WorkerPlan(
            worker_id=w,
            groups=sorted_groups,
            total_load=worker_load[w],
        )
        worker_plans.append(wp)
        total_dispatches += wp.num_dispatches

    makespan = max(worker_load) if worker_load else 0
    total_work = sum(m_k.values())
    efficiency = (total_work / (makespan * W)) * 100.0 if makespan > 0 else 0.0

    schedule = DispatchSchedule(
        worker_plans=worker_plans,
        active_workers=W,
        makespan=makespan,
        total_work=total_work,
        total_dispatches=total_dispatches,
        efficiency=efficiency,
        K=K,
        m_max=m_max,
        strategy=strategy,
    )

    logger.debug("Computed dispatch schedule:\n%s", schedule.summary())
    return schedule


class BranchScheduler:
    """Cached branch scheduler — recomputes only when K changes.

    Usage inside SaTTrainer::

        self._scheduler = BranchScheduler(W_max=config.solver_workers)

        # In _compute_multistep_targets:
        schedule = self._scheduler.get_schedule(K, m_max, strategy)
        for wp in schedule.worker_plans:
            pool.submit(worker_fn, wp)
    """

    def __init__(
        self,
        W_max: int = 4,
        adaptive_workers: bool = True,
    ):
        self.W_max = W_max
        self.adaptive_workers = adaptive_workers
        self._cache: Dict[Tuple[int, int, str], DispatchSchedule] = {}

    def get_schedule(
        self,
        K: int,
        m_max: int,
        strategy: str = "truncate",
    ) -> DispatchSchedule:
        """Return (possibly cached) dispatch schedule."""
        key = (K, m_max, strategy)
        if key not in self._cache:
            self._cache[key] = compute_dispatch_schedule(
                K,
                m_max,
                self.W_max,
                strategy,
                self.adaptive_workers,
            )
            logger.info(
                "Branch schedule computed for K=%d, m_max=%d: "
                "W*=%d, makespan=%d, efficiency=%.1f%%",
                K,
                m_max,
                self._cache[key].active_workers,
                self._cache[key].makespan,
                self._cache[key].efficiency,
            )
        return self._cache[key]

    def invalidate(self):
        """Clear the cache (e.g. if W_max changes)."""
        self._cache.clear()


def print_schedule_table(
    K_values: List[int],
    m_max: int = 5,
    W_max: int = 4,
    strategy: str = "truncate",
):
    """Pretty-print scheduling tables for multiple K values."""
    for K in K_values:
        sched = compute_dispatch_schedule(K, m_max, W_max, strategy)
        print(sched.summary())
        print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Solver branch scheduler demo")
    parser.add_argument("--K", type=int, nargs="+", default=[3, 5, 10, 20])
    parser.add_argument("--m-max", type=int, default=5)
    parser.add_argument("--W-max", type=int, default=4)
    parser.add_argument("--strategy", default="truncate", choices=["truncate", "fixed"])
    args = parser.parse_args()

    print_schedule_table(args.K, args.m_max, args.W_max, args.strategy)
