"""Exponax solver wrapper — JAX ↔ PyTorch bridge.

Wraps Exponax steppers into the :class:`PDESolver` protocol
so that they can be used as teacher solvers in SaTTrainer.

Bridge modes
------------
* ``"dlpack"`` — DLPack zero-copy: ``jnp.from_dlpack`` / ``torch.from_dlpack``.
  Requires JAX and PyTorch on the **same GPU**.
* ``"cpu"``    — CPU round-trip: ``Tensor → .cpu().numpy() → jnp.array → stepper() → np.array → Tensor``.
  Works across any device combination.

The ``"auto"`` mode selects DLPack when ``platform="gpu"``, CPU otherwise.

Platform selection
------------------
* ``"gpu"``  – sets ``JAX_PLATFORMS=cuda``; solver runs on the same GPU as student.
* ``"cpu"``  – sets ``JAX_PLATFORMS=cpu``; fallback when GPU memory is tight.

The platform **must** be set before the first JAX import.

Scenario defaults
-----------------
The :data:`SCENARIO_DEFAULTS` dict provides APEBench-matching defaults for
each supported scenario.  When constructing via :meth:`ExponaxSolver.from_config`,
user-supplied ``solver_config`` entries override these defaults.
"""

from __future__ import annotations
import logging
import os
from math import pi
from typing import Optional, Dict, Any, List
import numpy as np
import torch
from .base import PDESolver

logger = logging.getLogger(__name__)

SCENARIO_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "phy_kolm_flow": {
        "num_spatial_dims": 2,
        "domain_extent": 2 * pi,
        "num_points": 160,
        "dt": 0.1,
        "num_substeps": 20,
        "diffusivity": 0.01,
        "convection_scale": 1.0,
        "injection_mode": 4,
        "injection_scale": 1.0,
        "drag": -0.1,
        "order": 2,
        "dealiasing_fraction": 2 / 3,
        "num_circle_points": 16,
        "circle_radius": 1.0,
    },
    "diff_ks": {
        "num_spatial_dims": 2,
        "num_points": 160,
        "num_substeps": 1,
        "gammas": (0.0, 0.0, -1.2, 0.0, -15.0),
        "deltas": (0.0, 0.0, -6.0),
        "order": 2,
        "dealiasing_fraction": 2 / 3,
        "num_circle_points": 16,
        "circle_radius": 1.0,
    },
    "diff_burgers_sc": {
        "num_spatial_dims": 2,
        "num_points": 160,
        "num_substeps": 1,
        "gammas": (0.0, 0.0, 1.5, 0.0, 0.0),
        "deltas": (0.0, -1.5, 0.0),
        "order": 2,
        "dealiasing_fraction": 2 / 3,
        "num_circle_points": 16,
        "circle_radius": 1.0,
    },
    "phy_ns_velocity_3d": {
        "num_spatial_dims": 3,
        "domain_extent": 2 * pi,
        "num_points": 64,
        "dt": 0.1,
        "num_substeps": 20,
        "diffusivity": 0.01,
        "drag": 0.0,
        "order": 2,
        "dealiasing_fraction": 2 / 3,
        "num_circle_points": 16,
        "circle_radius": 1.0,
    },
    "phy_kolm_flow_3d": {
        "num_spatial_dims": 3,
        "domain_extent": 2 * pi,
        "num_points": 64,
        "dt": 0.1,
        "num_substeps": 20,
        "diffusivity": 0.01,
        "injection_mode": 4,
        "injection_scale": 1.0,
        "drag": -0.1,
        "order": 2,
        "dealiasing_fraction": 2 / 3,
        "num_circle_points": 16,
        "circle_radius": 1.0,
    },
}


def _set_jax_platform(platform: str):
    """Set JAX platform env var.  Must be called before the first JAX import."""
    if platform == "gpu":
        os.environ.setdefault("JAX_PLATFORMS", "cuda")
    elif platform == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    else:
        os.environ.setdefault("JAX_PLATFORMS", "cuda")


EXPONAX_GENERATIONS = ("0.1.0", "0.2.0")
_LEGACY_NONLIN_CLASSES: Dict[type, type] = {}


def _legacy_fft(self, u):
    """Exponax 0.1.0 ``BaseNonlinearFun.fft``: no post-dealiasing of the output."""
    from exponax._spectral import fft as _raw_fft

    return _raw_fft(u, num_spatial_dims=self.num_spatial_dims)


def _to_legacy_nonlin(value):
    """Recursively rebuild nonlinear funs with 0.1.0 ``fft`` semantics.

    Recursion is required: ``GeneralNonlinearFun`` (every ``diff_*`` scenario)
    holds convection / gradient-norm / polynomial children as fields, and those
    children are what actually call ``self.fft``.
    """
    import dataclasses
    from exponax.nonlin_fun._base import BaseNonlinearFun

    if isinstance(value, BaseNonlinearFun):
        cls = type(value)
        legacy_cls = _LEGACY_NONLIN_CLASSES.get(cls)
        if legacy_cls is None:
            legacy_cls = type(f"Exponax010{cls.__name__}", (cls,), {"fft": _legacy_fft})
            _LEGACY_NONLIN_CLASSES[cls] = legacy_cls
        new = object.__new__(legacy_cls)
        for f in dataclasses.fields(value):
            object.__setattr__(new, f.name, _to_legacy_nonlin(getattr(value, f.name)))
        return new
    if isinstance(value, (list, tuple)):
        return type(value)((_to_legacy_nonlin(v) for v in value))
    return value


def apply_legacy_dealiasing(stepper):
    """Return ``stepper`` with every nonlinear fun switched to 0.1.0 semantics."""
    import jax.tree_util as jtu
    from exponax.nonlin_fun._base import BaseNonlinearFun

    def is_nl(x):
        return isinstance(x, BaseNonlinearFun)

    return jtu.tree_map(
        lambda x: _to_legacy_nonlin(x) if is_nl(x) else x, stepper, is_leaf=is_nl
    )


def _build_stepper_exponax(scenario_name: str, config: Dict[str, Any]):
    """Build an Exponax stepper for a scenario.

    The 2D Navier-Stokes scenarios use vorticity (1 channel), the 3D ones such as
    ``phy_kolm_flow_3d`` use velocity (3 channels). The solver wrapper handles
    padding if the model operates on more channels.

    The *config* dict is merged on top of :data:`SCENARIO_DEFAULTS` so that
    users only need to specify the parameters they want to override.

    Returns:
        (stepper, num_solver_channels): stepper is a callable JAX stepper,
        num_solver_channels is the number of channels the stepper expects.
    """
    import exponax as ex

    defaults = SCENARIO_DEFAULTS.get(scenario_name, {})
    merged = {**defaults, **config}
    num_spatial_dims = merged.get("num_spatial_dims", 2)
    num_points = merged.get("num_points", 160)
    dt = merged.get("dt", 0.1)
    num_substeps = merged.get("num_substeps", 1)
    sub_dt = dt / num_substeps if num_substeps > 1 else dt
    if scenario_name in ("phy_kolm_flow", "kolm_flow"):
        base_stepper = ex.stepper.KolmogorovFlowVorticity(
            num_spatial_dims=num_spatial_dims,
            domain_extent=merged.get("domain_extent", 2 * pi),
            num_points=num_points,
            dt=sub_dt,
            diffusivity=merged.get("diffusivity", 0.01),
            convection_scale=merged.get("convection_scale", 1.0),
            injection_mode=merged.get("injection_mode", 4),
            injection_scale=merged.get("injection_scale", 1.0),
            drag=merged.get("drag", -0.1),
            order=merged.get("order", 2),
            dealiasing_fraction=merged.get("dealiasing_fraction", 2 / 3),
            num_circle_points=merged.get("num_circle_points", 16),
            circle_radius=merged.get("circle_radius", 1.0),
        )
    else:
        if scenario_name in ("phy_ns_velocity_3d", "ns_velocity_3d"):
            base_stepper = ex.stepper.NavierStokesVelocity(
                num_spatial_dims=3,
                domain_extent=merged.get("domain_extent", 2 * pi),
                num_points=num_points,
                dt=sub_dt,
                diffusivity=merged.get("diffusivity", 0.01),
                drag=merged.get("drag", 0.0),
                order=merged.get("order", 2),
                dealiasing_fraction=merged.get("dealiasing_fraction", 2 / 3),
                num_circle_points=merged.get("num_circle_points", 16),
                circle_radius=merged.get("circle_radius", 1.0),
            )
        elif scenario_name in ("phy_kolm_flow_3d", "kolm_flow_3d"):
            base_stepper = ex.stepper.KolmogorovFlowVelocity(
                num_spatial_dims=3,
                domain_extent=merged.get("domain_extent", 2 * pi),
                num_points=num_points,
                dt=sub_dt,
                diffusivity=merged.get("diffusivity", 0.01),
                drag=merged.get("drag", -0.1),
                injection_mode=merged.get("injection_mode", 4),
                injection_scale=merged.get("injection_scale", 1.0),
                order=merged.get("order", 2),
                dealiasing_fraction=merged.get("dealiasing_fraction", 2 / 3),
                num_circle_points=merged.get("num_circle_points", 16),
                circle_radius=merged.get("circle_radius", 1.0),
            )
        elif scenario_name in ("diff_ks", "diff_burgers_sc"):
            gammas = tuple(merged.get("gammas", (0.0, 0.0, 1.5, 0.0, 0.0)))
            deltas = tuple(merged.get("deltas", (0.0, -1.5, 0.0)))
            if num_substeps > 1:
                gammas = tuple((g / num_substeps for g in gammas))
                deltas = tuple((d / num_substeps for d in deltas))
            base_stepper = ex.stepper.generic.DifficultyNonlinearStepper(
                num_spatial_dims=num_spatial_dims,
                num_points=num_points,
                linear_difficulties=gammas,
                nonlinear_difficulties=deltas,
                order=merged.get("order", 2),
                dealiasing_fraction=merged.get("dealiasing_fraction", 2 / 3),
                num_circle_points=merged.get("num_circle_points", 16),
                circle_radius=merged.get("circle_radius", 1.0),
            )
        else:
            raise ValueError(
                f"Unknown scenario_name '{scenario_name}'. Supported: phy_kolm_flow, phy_decay_turb, phy_gs_type, phy_unbal_adv, phy_ns_velocity_3d, phy_kolm_flow_3d, diff_ks, diff_burgers_sc, and other diff_* difficulty-based scenarios."
            )
    num_solver_channels = base_stepper.num_channels
    if num_substeps > 1:
        stepper = ex.RepeatedStepper(base_stepper, num_substeps)
    else:
        stepper = base_stepper
    generation = str(merged.get("exponax_generation", "0.2.0"))
    if generation not in EXPONAX_GENERATIONS:
        raise ValueError(
            f"solver_config.exponax_generation={generation!r} is not one of {EXPONAX_GENERATIONS}. It must be the Exponax version that generated the dataset, otherwise the teacher differs from the data."
        )
    if generation == "0.1.0":
        stepper = apply_legacy_dealiasing(stepper)
    logger.info(
        f"Built stepper: {type(base_stepper).__name__}, dims={num_spatial_dims}, points={num_points}, dt={dt}, sub_dt={sub_dt}, substeps={num_substeps}, channels={num_solver_channels}, exponax_generation={generation}"
        + ""
    )
    return (stepper, num_solver_channels)


class ExponaxSolver(PDESolver):
    """Wraps an Exponax stepper as a PyTorch-compatible solver.

    Parameters
    ----------
    scenario_name : str
        Scenario key, e.g. ``"phy_kolm_flow_3d"``.
    scenario_kwargs : dict, optional
        Extra kwargs (e.g. ``num_spatial_dims``, ``domain_extent``,
        ``num_points``, ``dt``, ``diffusivity``, ...).
    platform : str
        ``"gpu"`` or ``"cpu"`` — where JAX runs the solver.
    use_vmap : bool
        If ``True``, use ``jax.vmap`` for batched evaluation.
    """

    def __init__(
        self,
        scenario_name: str = "phy_kolm_flow",
        scenario_kwargs: Optional[Dict[str, Any]] = None,
        platform: str = "gpu",
        use_vmap: bool = False,
        bridge_mode: str = "auto",
        precision: str = "float32",
    ):
        _set_jax_platform(platform)
        if precision == "float64":
            import os as _os

            _os.environ["JAX_ENABLE_X64"] = "1"
        import jax
        import jax.numpy as jnp
        import equinox as eqx

        self._jnp = jnp
        self._jax = jax
        self._platform = platform
        self._use_vmap = use_vmap
        self._solver_dtype = torch.float64 if precision == "float64" else torch.float32
        self._precision = precision
        if bridge_mode == "auto":
            self._bridge_mode = "dlpack" if platform == "gpu" else "cpu"
        else:
            self._bridge_mode = bridge_mode
        logger.info(
            f"Bridge mode: {self._bridge_mode} (requested: {bridge_mode}), precision: {precision} (dtype: {self._solver_dtype})"
        )
        scenario_kwargs = scenario_kwargs or {}
        self._stepper, self._num_solver_channels = _build_stepper_exponax(
            scenario_name, scenario_kwargs
        )
        self._scenario_name = scenario_name
        defaults = SCENARIO_DEFAULTS.get(scenario_name, {})
        self._merged_config = {**defaults, **scenario_kwargs}
        self._jitted_stepper = eqx.filter_jit(self._stepper)
        if use_vmap:
            self._vmapped_stepper = eqx.filter_jit(eqx.filter_vmap(self._stepper))
            self._build_fused_scanner()
        logger.info(
            f"ExponaxSolver: scenario={scenario_name}, stepper={type(self._stepper).__name__}, solver_channels={self._num_solver_channels}, platform={platform} (JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS', 'auto')}), vmap={use_vmap}, bridge={self._bridge_mode}, precision={precision}"
        )

    def _to_jax(self, u_pt: torch.Tensor):
        """PyTorch → JAX, respects bridge_mode and solver_dtype.

        Model outputs (possibly bf16/fp16 from AMP) are always cast to
        ``self._solver_dtype`` before transfer.
        """
        if self._bridge_mode == "dlpack":
            u_cast = u_pt.detach().to(self._solver_dtype).contiguous()
            if not u_cast.is_cuda:
                u_cast = u_cast.cuda()
            return self._jnp.from_dlpack(u_cast)
        else:
            u_np = u_pt.detach().cpu().to(self._solver_dtype).numpy()
            return self._jnp.array(u_np)

    def _to_torch(self, u_jax, device: torch.device) -> torch.Tensor:
        """JAX → PyTorch, always returns float32 on the specified device."""
        if self._bridge_mode == "dlpack":
            self._jax.block_until_ready(u_jax)
            return torch.from_dlpack(u_jax).float().to(device)
        else:
            return torch.from_numpy(np.array(u_jax)).float().to(device)

    def step(self, u: torch.Tensor, dt: Optional[float] = None) -> torch.Tensor:
        """Advance one sample by one macro step.

        Args:
            u: ``[C, *spatial]`` PyTorch tensor.
                If ``C > num_solver_channels``, extra channels are treated as
                zero-padding and preserved unchanged.
            dt: Ignored — Exponax steppers have dt baked in.

        Returns:
            Next state as a PyTorch tensor on the **same device** as input.
        """
        orig_device = u.device
        C_in = u.shape[0]
        C_solver = self._num_solver_channels
        u_solver = u[:C_solver]
        u_jax = self._to_jax(u_solver)
        u_next_jax = self._jitted_stepper(u_jax)
        u_next_solver = self._to_torch(u_next_jax, orig_device)
        if C_in > C_solver:
            u_next = torch.zeros_like(u, dtype=torch.float32, device=orig_device)
            u_next[:C_solver] = u_next_solver
            return u_next
        return u_next_solver

    def step_batch(self, u: torch.Tensor, dt: Optional[float] = None) -> torch.Tensor:
        """Batched step.

        Args:
            u: ``[B, C, *spatial]``.
            dt: Ignored.

        Returns:
            ``[B, C, *spatial]``.
        """
        if self._use_vmap:
            return self._step_batch_vmap(u)
        return super().step_batch(u, dt)

    def _step_batch_vmap(self, u: torch.Tensor) -> torch.Tensor:
        orig_device = u.device
        C_in = u.shape[1]
        C_solver = self._num_solver_channels
        u_solver = u[:, :C_solver]
        u_jax = self._to_jax(u_solver)
        u_next_jax = self._vmapped_stepper(u_jax)
        u_next_solver = self._to_torch(u_next_jax, orig_device)
        if C_in > C_solver:
            u_next = torch.zeros_like(u, dtype=torch.float32, device=orig_device)
            u_next[:, :C_solver] = u_next_solver
            return u_next
        return u_next_solver

    def _build_fused_scanner(self):
        """Pre-compile vmapped multi-step scanner for maximum throughput.

        Uses ``jax.lax.scan`` to fuse the chain loop into a single XLA
        program, and ``jax.vmap`` to vectorize across the batch dimension.
        The resulting ``_fused_multi_step(u0_batch, length)`` computes
        ``[B, length, C, *spatial]`` in **one** XLA dispatch.

        Different ``length`` values trigger separate compilations (cached
        after first call).  For ``m_max=5`` this means at most 5 programs.
        """
        import jax
        import equinox as eqx

        stepper = self._stepper

        def scan_body(carry, _):
            next_state = stepper(carry)
            return (next_state, next_state)

        def multi_step_single(u0, num_steps):
            """Chain num_steps solver applications: [S¹(u0), ..., S^n(u0)]."""
            _, trajectory = jax.lax.scan(scan_body, u0, None, length=num_steps)
            return trajectory

        def multi_step_batched(u0_batch, num_steps):
            return eqx.filter_vmap(lambda u0: multi_step_single(u0, num_steps))(
                u0_batch
            )

        self._fused_cache = {}

        def get_fused(length: int):
            if length not in self._fused_cache:
                self._fused_cache[length] = eqx.filter_jit(
                    lambda u: multi_step_batched(u, length)
                )
            return self._fused_cache[length]

        self._get_fused_multi_step = get_fused

    def multi_step_chain(self, u: torch.Tensor, num_steps: int) -> List[torch.Tensor]:
        """Compute [S¹(u), ..., S^n(u)] with a single JAX↔PyTorch round-trip.

        Intermediate states stay in JAX and are converted only at the end,
        avoiding ``num_steps - 1`` bridge round-trips.

        Args:
            u: Single sample ``[C, *spatial]``.
            num_steps: Number of solver steps to chain.

        Returns:
            List of ``num_steps`` tensors, each ``[C, *spatial]`` on same device.
        """
        orig_device = u.device
        C_in = u.shape[0]
        C_solver = self._num_solver_channels
        u_jax = self._to_jax(u[:C_solver])
        results_jax = []
        for _ in range(num_steps):
            u_jax = self._jitted_stepper(u_jax)
            results_jax.append(u_jax)
        results = []
        for r_jax in results_jax:
            r_torch = self._to_torch(r_jax, orig_device)
            if C_in > C_solver:
                full = torch.zeros(
                    C_in, *u.shape[1:], dtype=torch.float32, device=orig_device
                )
                full[:C_solver] = r_torch
                r_torch = full
            results.append(r_torch)
        return results

    def multi_step_chain_batch(
        self, u: torch.Tensor, num_steps: int, dt: Optional[float] = None
    ) -> List[torch.Tensor]:
        """Batched multi-step chain: u is [B, C, *spatial].

        Uses the fused ``vmap + lax.scan`` path when ``use_vmap=True``,
        otherwise per-sample chains.

        Returns:
            List of ``num_steps`` tensors, each ``[B, C, *spatial]``.
        """
        if self._use_vmap:
            return self._multi_step_chain_fused(u, num_steps)
        else:
            return self._multi_step_chain_sequential(u, num_steps)

    def _multi_step_chain_sequential(
        self, u: torch.Tensor, num_steps: int
    ) -> List[torch.Tensor]:
        """Per-sample chains, one bridge round-trip per sample."""
        B = u.shape[0]
        all_chains = [self.multi_step_chain(u[i], num_steps) for i in range(B)]
        return [
            torch.stack([all_chains[b][j] for b in range(B)]) for j in range(num_steps)
        ]

    def _multi_step_chain_fused(
        self, u: torch.Tensor, num_steps: int
    ) -> List[torch.Tensor]:
        """Fused vmap + lax.scan: one XLA dispatch per call."""
        orig_device = u.device
        B, C_in = (u.shape[0], u.shape[1])
        C_solver = self._num_solver_channels
        u_jax = self._to_jax(u[:, :C_solver])
        fused_fn = self._get_fused_multi_step(num_steps)
        traj_jax = fused_fn(u_jax)
        traj_torch = self._to_torch(traj_jax, orig_device)
        results = []
        for j in range(num_steps):
            step_result = traj_torch[:, j]
            if C_in > C_solver:
                full = torch.zeros(
                    B, C_in, *u.shape[2:], dtype=torch.float32, device=orig_device
                )
                full[:, :C_solver] = step_result
                step_result = full
            results.append(step_result)
        return results

    @property
    def macro_dt(self) -> float:
        """Physical time elapsed per call to :meth:`step`.

        This is the *macro* dt (= ``dt`` in solver_config), NOT the
        internal sub-step dt.  For Exponax ETDRK steppers the dt is
        baked into the stepper at construction time.
        """
        return float(self._merged_config.get("dt", 1.0))

    @property
    def supports_batch(self) -> bool:
        return self._use_vmap

    @property
    def preferred_device(self) -> str:
        return self._platform

    @property
    def merged_config(self) -> Dict[str, Any]:
        """Return the full merged solver config (defaults + user overrides).

        Useful for logging and for verifying that all physical parameters
        are set as intended.
        """
        return dict(self._merged_config)

    def solver_info(self) -> Dict[str, Any]:
        return {
            "scenario": self._scenario_name,
            "stepper_class": type(self._stepper).__name__,
            "macro_dt": self.macro_dt,
            "merged_config": self._merged_config,
            "exponax_generation": str(
                self._merged_config.get("exponax_generation", "0.2.0")
            ),
            "platform": self._platform,
            "use_vmap": self._use_vmap,
        }

    @classmethod
    def from_config(cls, config) -> "ExponaxSolver":
        """Create solver from SaTConfig.

        Scenario-aware defaults from :data:`SCENARIO_DEFAULTS` are used
        as a base; any entries in ``config.solver_config`` override them.
        """
        return cls(
            scenario_name=config.solver_pde_type,
            scenario_kwargs={
                "num_spatial_dims": config.num_spatial_dims,
                "num_points": config.spatial_size,
                **config.solver_config,
            },
            platform=config.solver_platform,
            use_vmap=config.solver_backend
            in ("state_vectorization", "solver_vectorization", "lpt"),
            bridge_mode=getattr(config, "solver_bridge", "auto"),
            precision=getattr(config, "solver_precision", "float32"),
        )
