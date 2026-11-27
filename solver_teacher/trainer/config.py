"""SaTConfig: configuration for Solver-as-Teacher experiments."""

from __future__ import annotations
import json as _json
import os
import yaml
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)
_SAVED_SOLVER_CONFIG_ON_LOAD: Optional[Dict[str, Any]] = None


@dataclass
class SaTConfig:
    """Master config for Solver-as-Teacher training.

    Every hyperparameter is exposed here so experiments are fully
    reproducible from a single YAML file.
    """

    seed: int = 42
    task: str = ""
    model_name: str = "p3d"
    model_type: str = "P3D-S"
    model_checkpoint: Optional[str] = None
    allow_from_scratch: bool = False
    pde_class_idx: int = 0
    model_config: Dict[str, Any] = field(
        default_factory=lambda: {
            "in_channels": 2,
            "out_channels": 2,
            "sample_size": 160,
            "patch_size": 4,
            "periodic": True,
        }
    )
    peft_strategy: str = "none"
    peft_config: Dict[str, Any] = field(
        default_factory=lambda: {
            "r": 16,
            "lora_alpha": 32,
            "target_modules": ["qkv_proj", "out_proj"],
            "lora_dropout": 0.05,
        }
    )
    solver_type: str = "exponax"
    solver_pde_type: str = "phy_kolm_flow"
    solver_config: Dict[str, Any] = field(default_factory=dict)
    solver_platform: str = "gpu"
    solver_backend: str = "state_vectorization"
    solver_workers: int = 4
    solver_bridge: str = "auto"
    solver_precision: str = "float32"
    warmup_phase: Optional[Dict[str, Any]] = None
    phase: str = "sat"
    num_epochs: int = 10
    max_steps: int = -1
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 0.0001
    auto_scale_lr: bool = False
    weight_decay: float = 0.0
    lr_scheduler_type: str = "plateau"
    warmup_ratio: float = 0.05
    warmup_steps: int = 0
    lr_end_factor: float = 0.0
    cosine_restart_period: int = 0
    plateau_patience: int = 0
    plateau_factor: float = 0.5
    plateau_reset_lr: bool = True
    max_grad_norm: float = 1.0
    mixed_precision: str = "bf16"
    gradient_checkpointing: bool = True
    rollout_horizon_init: int = 5
    rollout_horizon_max: int = 50
    rollout_horizon_end_epoch: Optional[int] = None
    rollout_horizon_schedule: str = "linear"
    detach_rollout: bool = True
    multistep_lookahead: int = 1
    multistep_decay: float = 1.0
    trajectory_decay: float = 1.0
    multistep_strategy: str = "truncate"
    loss_type: str = "composite"
    loss_config: Dict[str, Dict] = field(
        default_factory=lambda: {
            "mse": {"weight": 1.0},
            "sobolev": {"weight": 0.0, "order": 1},
        }
    )
    loss_channel_weights: Optional[List[float]] = None
    use_replay: bool = False
    replay_buffer_size: int = 50000
    replay_ratio: float = 0.5
    dataset_root: str = "Dataset"
    train_data_path: str = ""
    eval_data_path: str = ""
    pad_channels: int = 0
    dataset_unroll_steps: Optional[int] = None
    num_spatial_dims: int = 2
    sft_detach_rollout: bool = True
    sft_drop_last: bool = False
    sat_drop_last: bool = False
    frame_plot_every: int = 1
    num_workers: int = 0
    eval_strategy: str = "steps"
    eval_steps: int = 100
    eval_horizons: List[int] = field(default_factory=lambda: [10, 50, 200])
    eval_metrics: List[str] = field(
        default_factory=lambda: ["rmse", "sobolev_h1", "energy_spectrum"]
    )
    save_best_metric: Optional[str] = None
    results_root: str = "Results"
    weights_root: str = "Weights"
    output_dir: str = ""
    run_id: Optional[str] = None
    logging_steps: int = 10
    save_steps: int = 2000
    save_total_limit: int = 3
    resume: bool = False
    resume_reset_lr_scheduler: bool = False
    report_to: str = "none"
    run_name: Optional[str] = None
    callbacks: List[str] = field(
        default_factory=lambda: ["logging", "checkpoint", "nan_detection"]
    )
    early_stopping_patience: int = 10
    early_stopping_metric: str = "eval_medium_rmse"

    @property
    def spatial_size(self) -> int:
        """Points per spatial axis of the data this run trains on."""
        num_points = (self.solver_config or {}).get("num_points")
        if num_points:
            return int(num_points)
        return int(self.model_config.get("sample_size") or 160)

    def build_run_descriptor(self) -> str:
        """Build a short human-readable descriptor from key hyperparameters."""
        parts = []
        if self.warmup_phase is not None:
            wp_epochs = self.warmup_phase.get("num_epochs", self.num_epochs)
            parts.append(f"wp{wp_epochs}")
        parts.append(f"e{self.num_epochs}")
        if self.phase in ("sat",) and self.multistep_lookahead > 1:
            parts.append(f"m{self.multistep_lookahead}")
        if self.phase in ("sat",):
            parts.append(f"K{self.rollout_horizon_init}-{self.rollout_horizon_max}")
        if self.phase == "sft" and self.rollout_horizon_max > 1:
            parts.append(f"u{self.rollout_horizon_max}")
        if self.peft_strategy == "lora":
            parts.append(f"r{self.peft_config.get('r', '?')}")
        lr = self.learning_rate
        if lr >= 0.01:
            lr_str = f"{lr:g}"
        else:
            exp = int(f"{lr:.0e}".split("e")[1])
            mantissa = lr / 10**exp
            if mantissa == int(mantissa):
                lr_str = f"{int(mantissa)}e{exp}"
            else:
                lr_str = f"{mantissa:g}e{exp}"
        parts.append(f"lr{lr_str}")
        cw = self.loss_channel_weights
        if cw is not None and any((w != cw[0] for w in cw)):
            if all((float(w).is_integer() and 0 <= w <= 9 for w in cw)):
                parts.append("cw" + "".join((str(int(w)) for w in cw)))
            else:
                import hashlib

                digest = hashlib.sha1(
                    ",".join((f"{float(w):g}" for w in cw)).encode()
                ).hexdigest()[:6]
                parts.append(f"cw{digest}")
        return "_".join(parts)

    def to_dict(self) -> dict:
        """Convert config to plain dict (for logging/saving)."""
        return asdict(self)

    def save_yaml(self, path: str) -> None:
        """Save config to YAML file.

        Data paths are stored as raw relative paths (without dataset_root
        prefix) so that ``__post_init__`` can re-resolve them idempotently
        on reload.
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        d = self.to_dict()
        root_prefix = d.get("dataset_root", "") + os.sep
        for key in ("train_data_path", "eval_data_path"):
            val = d.get(key, "")
            if val and (not os.path.isabs(val)):
                while val.startswith(root_prefix):
                    val = val[len(root_prefix) :]
                d[key] = val
        with open(path, "w") as f:
            yaml.safe_dump(d, f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(
        cls, path: str, overrides: Optional[Dict] = None, set_overrides=None
    ) -> "SaTConfig":
        """Load config from YAML file with optional overrides.

        Args:
            path: Path to YAML config file.
            overrides: Dict of key-value overrides applied after loading.

        Returns:
            SaTConfig instance.
        """
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        if overrides:
            raw.update(overrides)
        if set_overrides:
            cls.apply_set_overrides(raw, set_overrides)
        global _SAVED_SOLVER_CONFIG_ON_LOAD
        prev = _SAVED_SOLVER_CONFIG_ON_LOAD
        _SAVED_SOLVER_CONFIG_ON_LOAD = (
            dict(raw["solver_config"] or {}) if "solver_config" in raw else None
        )
        try:
            return cls.from_dict(raw)
        finally:
            _SAVED_SOLVER_CONFIG_ON_LOAD = prev

    @classmethod
    def from_dict(cls, values):
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown SaT configuration fields: {sorted(unknown)}")
        return cls(**values)

    _MERGEABLE_BLOCKS = ("warmup_phase",)

    @staticmethod
    def _deep_merge(base: dict, override: dict) -> dict:
        """Merge ``override`` into ``base`` (override wins)."""
        merged = dict(base)
        for key, value in override.items():
            existing = merged.get(key)
            if (
                key in SaTConfig._MERGEABLE_BLOCKS
                and isinstance(existing, dict)
                and isinstance(value, dict)
            ):
                merged[key] = {**existing, **value}
            else:
                merged[key] = value
        return merged

    @staticmethod
    def _resolve_solver_name(
        solver: Optional[str], method_raw: dict, task: Optional[str]
    ) -> str:
        """Pick the solver config to load."""
        if solver:
            return solver
        if method_raw.get("solver_type"):
            return str(method_raw["solver_type"])
        if task:
            from solver_teacher.task_registry import get_task_info

            try:
                declared = get_task_info(task).get("solver_type")
            except (FileNotFoundError, KeyError):
                declared = None
            if declared:
                return str(declared)
        return "exponax"

    @classmethod
    def _load_solver_config(cls, solver_name: str) -> dict:
        """Load configs/solvers/<name>.yaml, or {} when the solver has no file.

        Located package-root-first then CWD, matching task_registry /
        model_registry so composition does not depend on the caller's CWD.
        """
        from pathlib import Path

        here = Path(__file__).resolve().parent
        candidates = (
            here.parent / "configs" / "solvers" / f"{solver_name}.yaml",
            Path.cwd() / "configs" / "solvers" / f"{solver_name}.yaml",
        )
        for candidate in candidates:
            if candidate.is_file():
                with open(candidate, "r") as f:
                    return yaml.safe_load(f) or {}
        logger.warning(
            f"No solver config found for {solver_name!r} (looked in {[str(c) for c in candidates]}); relying on solver_type={solver_name!r} and its defaults."
        )
        return {}

    @classmethod
    def from_composition(
        cls,
        method_config_path,
        model_profile=None,
        task=None,
        solver=None,
        set_overrides=None,
        typed_overrides=None,
    ):
        """Compose a method, model and PDE task; explicit overrides win."""
        from solver_teacher.model_registry import get_model_info
        from solver_teacher.task_registry import get_task_info

        with open(method_config_path) as stream:
            method = yaml.safe_load(stream) or {}
        task_name = task or method.get("task")
        task_info = get_task_info(task_name) if task_name else {}
        solver_name = solver or task_info.get(
            "solver_type", method.get("solver_type", "exponax")
        )
        solver_cfg = dict(cls._load_solver_config(solver_name))
        solver_overrides = solver_cfg.pop("overrides", {}) or {}
        raw = cls._deep_merge({**solver_cfg, **method}, solver_overrides)
        raw["solver_type"] = solver_name
        if model_profile:
            profile = get_model_info(model_profile)
            for key in (
                "model_name",
                "model_type",
                "peft_strategy",
                "allow_from_scratch",
            ):
                if key in profile:
                    raw.setdefault(key, profile[key])
            for key in ("model_config", "peft_config"):
                raw[key] = {**profile.get(key, {}), **raw.get(key, {})}
            if raw.get("warmup_phase") is not None:
                raw["warmup_phase"] = {
                    **profile.get("warmup_defaults", {}),
                    **raw["warmup_phase"],
                }
            elif not raw.get("model_checkpoint"):
                checkpoint = profile.get("warmup_defaults", {}).get("model_checkpoint")
                if checkpoint:
                    raw["model_checkpoint"] = checkpoint
        if task_name:
            raw["task"] = task_name
        for key, value in task_info.items():
            if key in cls.__dataclass_fields__ and key not in ("label", "model_config"):
                raw.setdefault(key, value)
        if set_overrides:
            cls.apply_set_overrides(raw, set_overrides)
        raw.update(typed_overrides or {})
        return cls.from_dict(raw)

    @staticmethod
    def apply_set_overrides(raw, items):
        """Apply dotted CLI fields in place without discarding sibling keys."""
        for item in items:
            if "=" not in item:
                raise ValueError(f"Expected key=value, got {item!r}")
            key, value = item.split("=", 1)
            parts = key.split(".")
            cursor = raw
            for part in parts[:-1]:
                cursor = cursor.setdefault(part, {})
                if not isinstance(cursor, dict):
                    raise ValueError(f"Cannot set nested field {key!r}")
            cursor[parts[-1]] = yaml.safe_load(value)

    @staticmethod
    def _parse_set_overrides(set_args: list) -> Dict[str, Any]:
        """Parse ``--set key=value key2=value2`` into a dict.

        Values are parsed using ``yaml.safe_load()`` for type inference:
          - ``batch_size=8`` → int
          - ``learning_rate=1e-4`` → float
          - ``task=kf3d`` → str
          - ``eval_horizons=[10,30]`` → list

        Supports dot-notation for nested fields:
          - ``peft_config.r=16`` → {"peft_config": {"r": 16}}

        Returns:
            Dict of parsed overrides.
        """
        result: Dict[str, Any] = {}
        for arg in set_args:
            if "=" not in arg:
                raise ValueError(
                    f"Invalid --set format: '{arg}'. Expected 'key=value'."
                )
            key, value_str = arg.split("=", 1)
            try:
                value = yaml.safe_load(value_str)
            except yaml.YAMLError:
                value = value_str
            if "." in key:
                parts = key.split(".")
                d = result
                for part in parts[:-1]:
                    d = d.setdefault(part, {})
                d[parts[-1]] = value
            else:
                result[key] = value
        return result

    @property
    def on_policy_phase(self):
        return "sat"

    @property
    def method_label(self):
        """Method name used in logs, plots and run directories."""
        from solver_teacher.util.run_directory import METHOD_MAP

        return METHOD_MAP[self.phase]

    def __post_init__(self):
        """Validate config after initialization."""
        _FLOAT_FIELDS = (
            "learning_rate",
            "weight_decay",
            "warmup_ratio",
            "max_grad_norm",
            "multistep_decay",
            "trajectory_decay",
        )
        _BOOL_FIELDS = ("allow_from_scratch",)
        _INT_FIELDS = ()
        for fname in _INT_FIELDS:
            val = getattr(self, fname)
            if isinstance(val, str):
                try:
                    setattr(self, fname, int(val))
                except ValueError:
                    raise ValueError(f"Cannot convert {fname}={val!r} to int")
        for fname in _BOOL_FIELDS:
            val = getattr(self, fname)
            if isinstance(val, str):
                setattr(self, fname, val.lower() in ("true", "1", "yes"))
        for fname in _FLOAT_FIELDS:
            val = getattr(self, fname)
            if isinstance(val, str):
                try:
                    setattr(self, fname, float(val))
                except ValueError:
                    raise ValueError(f"Cannot convert {fname}={val!r} to float")
        VALID_PHASES = ("sft", "sat")
        assert self.phase in VALID_PHASES, (
            f"Invalid phase: {self.phase}. Must be one of {VALID_PHASES}."
        )
        if self.solver_type != "exponax":
            raise ValueError("Supported numerical teacher: exponax")
        if self.mixed_precision is False:
            self.mixed_precision = "no"
        assert self.mixed_precision in ("no", "fp16", "bf16"), (
            f"Invalid mixed_precision: {self.mixed_precision!r}. Must be 'no', 'fp16' or 'bf16' (note YAML reads a bare `no` as False)."
        )
        assert self.peft_strategy in ("none", "lora", "full"), (
            f"Invalid peft_strategy: {self.peft_strategy}"
        )
        if not self.model_checkpoint:
            if (
                self.warmup_phase is None
                and (not self.resume)
                and (not self.allow_from_scratch)
            ):
                raise ValueError(
                    "model_checkpoint is required. SaT post-trains a pretrained model — training from scratch is not supported. Set model_checkpoint to a pretrained weights path (e.g. 'Weights/pretrained/p3d/P3D-S/'). Alternatively, set warmup_phase to embed a warmup SFT that auto-produces the checkpoint, or set allow_from_scratch=true for a model that has no pretrained weights."
                )
            elif self.resume:
                logger.info(
                    "model_checkpoint is empty but resume=True — full state will be restored from trainer checkpoint."
                )
            elif self.warmup_phase is not None:
                logger.info(
                    "model_checkpoint is empty but warmup_phase is set — checkpoint will be auto-filled after warmup runs."
                )
            else:
                logger.info(
                    "model_checkpoint is empty and allow_from_scratch=True — model will be initialized from scratch (no pretrained weights)."
                )
        elif not os.path.exists(self.model_checkpoint) and (not self.resume):
            raise FileNotFoundError(
                f"model_checkpoint not found: {self.model_checkpoint!r}. Check the path or download pretrained weights first."
            )
        assert self.solver_platform in ("gpu", "cpu"), (
            f"Invalid solver_platform: {self.solver_platform}. Must be 'gpu' or 'cpu'."
        )
        assert self.solver_bridge in ("auto", "dlpack", "cpu"), (
            f"Invalid solver_bridge: {self.solver_bridge}. Must be 'auto', 'dlpack', or 'cpu'."
        )
        assert self.solver_precision in ("float64", "float32"), (
            f"Invalid solver_precision: {self.solver_precision}. Must be 'float64' or 'float32'."
        )
        if (
            self.solver_type == "exponax"
            and self.solver_bridge == "dlpack"
            and self.solver_platform == "cpu"
        ):
            raise ValueError(
                "solver_bridge='dlpack' requires solver_platform='gpu'. DLPack zero-copy only works when JAX and PyTorch share the same GPU."
            )
        _BACKEND_ALIASES = {
            "depth_first": "state_vectorization",
            "sequential": "state_vectorization",
            "vmap": "state_vectorization",
            "full_solvers": "solver_vectorization",
            "fused": "solver_vectorization",
            "pool": "lpt",
            "processpool": "lpt",
        }
        if self.solver_backend in _BACKEND_ALIASES:
            self.solver_backend = _BACKEND_ALIASES[self.solver_backend]
        assert self.solver_backend in (
            "state_vectorization",
            "solver_vectorization",
            "lpt",
        ), (
            f"Invalid solver_backend: {self.solver_backend}. Must be 'state_vectorization', 'solver_vectorization', or 'lpt'."
        )
        assert self.rollout_horizon_init <= self.rollout_horizon_max, (
            "rollout_horizon_init must be <= rollout_horizon_max"
        )
        assert self.rollout_horizon_schedule in ("linear", "exponential"), (
            f"rollout_horizon_schedule must be 'linear' or 'exponential', got '{self.rollout_horizon_schedule}'"
        )
        assert self.multistep_lookahead >= 1, (
            f"multistep_lookahead must be >= 1, got {self.multistep_lookahead}"
        )
        assert 0 < self.multistep_decay <= 1.0, (
            f"multistep_decay must be in (0, 1], got {self.multistep_decay}"
        )
        assert 0 < self.trajectory_decay <= 1.0, (
            f"trajectory_decay must be in (0, 1], got {self.trajectory_decay}"
        )
        assert self.multistep_strategy in ("truncate", "fixed"), (
            f"multistep_strategy must be 'truncate' or 'fixed', got '{self.multistep_strategy}'"
        )
        if self.dataset_unroll_steps is not None:
            if float(self.dataset_unroll_steps) != int(self.dataset_unroll_steps):
                raise ValueError(
                    f"dataset_unroll_steps must be an integer, got {self.dataset_unroll_steps!r}"
                )
            self.dataset_unroll_steps = int(self.dataset_unroll_steps)
            assert self.dataset_unroll_steps >= 1, (
                f"dataset_unroll_steps must be >= 1, got {self.dataset_unroll_steps}"
            )
            if self.phase == "sft":
                assert self.dataset_unroll_steps >= self.rollout_horizon_max, (
                    f"dataset_unroll_steps={self.dataset_unroll_steps} < rollout_horizon_max={self.rollout_horizon_max}: phase '{self.phase}' consumes rollout_horizon_max reference frames per window."
                )
        if self.loss_channel_weights is not None:
            from solver_teacher.losses.channel_weights import parse_channel_weights

            weights = parse_channel_weights(self.loss_channel_weights)
            self.loss_channel_weights = [float(w) for w in weights.tolist()]
        if self.task:
            from solver_teacher.task_registry import resolve_task

            resolve_task(self)
        if self.loss_channel_weights is not None:
            expected = (self.model_config or {}).get("in_channels")
            if expected and len(self.loss_channel_weights) != int(expected):
                raise ValueError(
                    f"loss_channel_weights has {len(self.loss_channel_weights)} entries but the model has {int(expected)} input channels (task '{self.task}'). These must match: the weights index the state's channel axis."
                )
        if self.train_data_path and (not os.path.isabs(self.train_data_path)):
            if not self.train_data_path.startswith(self.dataset_root + os.sep):
                self.train_data_path = os.path.join(
                    self.dataset_root, self.train_data_path
                )
        if self.eval_data_path and (not os.path.isabs(self.eval_data_path)):
            if not self.eval_data_path.startswith(self.dataset_root + os.sep):
                self.eval_data_path = os.path.join(
                    self.dataset_root, self.eval_data_path
                )
        self._resolve_solver_config_from_data()
        if self.run_name is None:
            self.run_name = f"{self.model_name}_{self.solver_pde_type}_{self.phase}"
        if not self.output_dir or self.output_dir == "./outputs":
            from solver_teacher.util.run_directory import build_run_dir, get_now_string

            if self.run_id is None:
                self.run_id = get_now_string()
            self.output_dir = build_run_dir(
                root=self.results_root,
                model_name=self.model_name,
                model_type=self.model_type,
                method=self.phase,
                task=self.task if self.task else self.solver_pde_type,
                descriptor=self.build_run_descriptor(),
                run_id=self.run_id,
            )

    _SOLVER_INFO_KEYS = frozenset(
        {
            "num_spatial_dims",
            "num_points",
            "dt",
            "num_substeps",
            "domain_extent",
            "diffusivity",
            "injection_mode",
            "injection_scale",
            "drag",
            "order",
            "dealiasing_fraction",
            "num_circle_points",
            "circle_radius",
            "convection_scale",
            "vorticity_convection_scale",
            "gammas",
            "deltas",
            "convection_sc_delta",
            "diffusion_gamma",
            "gradient_norm_delta",
            "hyp_diffusion_gamma",
            "dispersion_gamma",
            "reactivity",
            "critical_number",
            "polynomial_coefficients",
            "feed_rate",
            "kill_rate",
            "diffusivity_1",
            "diffusivity_2",
        }
    )

    def _resolve_solver_config_from_data(self):
        """Auto-load solver_config from data's companion JSON metadata.

        Supports two JSON formats:

        1. **generate_apebench.py** output::

               {"solver_config": {...}, "solver_pde_type": "..."}

        2. **HuggingFace APEBench-scraped** output::

               {"info": {"gammas": [...], "deltas": [...], ...}}

        Merge order: ``JSON base`` → ``YAML solver_config overrides``.
        If YAML has ``solver_config: {}``, all physics come from JSON.
        If YAML has partial overrides, those win over JSON values.
        If no JSON exists, only the YAML values are used.
        """
        if not self.train_data_path:
            return
        json_path = None
        for split_ext in ("_train.npy", "_train.h5", "_train.hdf5"):
            if self.train_data_path.endswith(split_ext):
                json_path = self.train_data_path[: -len(split_ext)] + ".json"
                break
        if json_path is None or not os.path.exists(json_path):
            return
        try:
            with open(json_path) as f:
                meta = _json.load(f)
        except Exception as exc:
            logger.warning(f"Failed to read data metadata {json_path}: {exc}")
            return
        data_solver_config = meta.get("solver_config", {})
        data_pde_type = meta.get("solver_pde_type", "")
        data_generation = meta.get("exponax_generation")
        if not data_solver_config and "info" in meta:
            info = meta["info"]
            data_solver_config = {
                k: v for k, v in info.items() if k in self._SOLVER_INFO_KEYS
            }
            for tup_key in ("gammas", "deltas", "polynomial_coefficients"):
                if tup_key in data_solver_config and isinstance(
                    data_solver_config[tup_key], list
                ):
                    data_solver_config[tup_key] = tuple(data_solver_config[tup_key])
            logger.info(
                f"Using HuggingFace APEBench 'info' format from {json_path} (extracted {len(data_solver_config)} solver params)"
            )
        if not data_solver_config and "apebench_kwargs" in meta:
            ak = meta["apebench_kwargs"]
            data_solver_config = {
                k: v for k, v in ak.items() if k in self._SOLVER_INFO_KEYS
            }
            if data_solver_config:
                logger.info(
                    f"Using 'apebench_kwargs' fallback from {json_path} (extracted {len(data_solver_config)} solver params: {list(data_solver_config.keys())})"
                )
        if data_generation is not None:
            data_solver_config = {
                **data_solver_config,
                "exponax_generation": str(data_generation),
            }
        saved = _SAVED_SOLVER_CONFIG_ON_LOAD
        if (
            getattr(self, "resume", False)
            and saved is not None
            and (os.environ.get("SAT_ALLOW_SOLVER_DRIFT_ON_RESUME") != "1")
        ):
            injected = sorted((k for k in data_solver_config if k not in saved))
            if injected:
                detail = "\n  ".join(
                    (
                        f"{k}: not in the saved config -> data JSON has {data_solver_config[k]!r}"
                        for k in injected
                    )
                )
                raise ValueError(
                    f"Refusing to resume: the solver settings stored with the data differ from those this run was started with, so the remaining epochs would use a different teacher.\n  {detail}\n  data JSON: {json_path}\nStart a fresh run instead. To resume anyway, set SAT_ALLOW_SOLVER_DRIFT_ON_RESUME=1."
                )
        if not data_solver_config:
            return
        yaml_overrides = dict(self.solver_config)
        merged = {**data_solver_config, **yaml_overrides}
        self.solver_config = merged
        if data_pde_type and data_pde_type != self.solver_pde_type:
            logger.info(
                f"Auto-setting solver_pde_type from data: '{self.solver_pde_type}' → '{data_pde_type}'"
            )
            self.solver_pde_type = data_pde_type
        logger.info(
            f"Auto-loaded solver_config from {json_path}"
            + (f" (YAML overrides: {yaml_overrides})" if yaml_overrides else "")
        )

    def build_warmup_config(self, run_id=None):
        """Construct SFT warm-up while preserving data and solver metadata."""
        if self.warmup_phase is None:
            raise ValueError("warmup_phase is not set")
        base = self.to_dict()
        base.update(
            phase="sft",
            warmup_phase=None,
            output_dir="",
            run_id=run_id,
            dataset_unroll_steps=None,
            resume=False,
        )
        base.update(self.warmup_phase)
        base["warmup_phase"] = None
        if "rollout_horizon_init" not in self.warmup_phase:
            base["rollout_horizon_init"] = min(
                base["rollout_horizon_init"], base["rollout_horizon_max"]
            )
        return type(self).from_dict(base)

    def get_run_manager(self):
        """Get a RunDirectoryManager for this config.

        When ``output_dir`` is already populated (e.g. loaded from a saved
        config during resume), the descriptor is extracted from it so that
        CLI overrides like ``--num_epochs`` don't redirect to a different
        directory.

        Returns:
            RunDirectoryManager with matching hierarchy and run_id.
        """
        from solver_teacher.util.run_directory import RunDirectoryManager

        if self.output_dir and self.run_id and (self.run_id in self.output_dir):
            import pathlib

            parts = pathlib.PurePosixPath(self.output_dir).parts
            try:
                rid_idx = parts.index(self.run_id)
                descriptor = parts[rid_idx - 1] if rid_idx >= 1 else ""
            except (ValueError, IndexError):
                descriptor = self.build_run_descriptor()
        else:
            descriptor = self.build_run_descriptor()
        return RunDirectoryManager(
            results_root=self.results_root,
            weights_root=self.weights_root,
            model_name=self.model_name,
            model_type=self.model_type,
            method=self.phase,
            task=self.task if self.task else self.solver_pde_type,
            descriptor=descriptor,
            run_id=self.run_id,
        )
