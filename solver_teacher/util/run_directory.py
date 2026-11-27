"""Local result and checkpoint paths for SaT/SFT training."""

from __future__ import annotations

import os
from typing import Optional

from datetime import datetime
import secrets


def get_now_string():
    """Timestamp with milliseconds and a random suffix for run directories."""
    now = datetime.now()
    return f"{now:%y%m%d-%H%M%S}-{now.microsecond // 1000:03d}-{secrets.token_hex(1)}"


# Directory names for model_name values.
MODEL_TYPE_MAP = {
    "p3d": "P3D",
}

# Paper method names, also used as run-directory names.
METHOD_MAP = {
    "sft": "SFT",
    "sat": "SaT-0",
    "pretrained": "pretrained",
}


def _resolve_model_type(model_name: str) -> str:
    """Convert config model_name to directory-friendly ModelType string."""
    return MODEL_TYPE_MAP.get(model_name, model_name)


def _resolve_method(phase: str) -> str:
    """Convert config phase to directory-friendly Method string."""
    return METHOD_MAP.get(phase, phase)


def _resolve_task(task_name: str) -> str:
    """Convert task name to a clean directory name.

    Strips common prefixes like 'phy_' for cleaner paths.
    """
    if task_name.startswith("phy_"):
        return task_name[4:]
    return task_name


def build_run_dir(
    root: str,
    model_name: str,
    model_type: str,
    method: str,
    task: str,
    descriptor: str = "",
    run_id: Optional[str] = None,
) -> str:
    """Build the hierarchical path: {root}/{ModelType}/{ModelName}/{Method}/{Task}/{descriptor}/{run_id}/.

    Args:
        root: Base directory (e.g., "Results" or "Weights").
        model_name: Config model_name (e.g., "p3d").
        model_type: Model size variant (e.g., "P3D-S").
        method: Training phase or method name (e.g., "sat" or "SaT-0").
        task: Task name (e.g., "kf3d").
        descriptor: Human-readable config summary (e.g., "wp40_e80_r32_lr1e-4").
            When empty, the descriptor layer is omitted.
        run_id: Unique run identifier from get_now_string(). Auto-generated if None.

    Returns:
        Full path to the run directory.
    """
    model_type_dir = _resolve_model_type(model_name)
    method_dir = _resolve_method(method) if method in METHOD_MAP else method

    if run_id is None:
        run_id = get_now_string()

    task_clean = _resolve_task(task)

    if descriptor:
        return os.path.join(
            root, model_type_dir, model_type, method_dir, task_clean, descriptor, run_id
        )
    else:
        return os.path.join(
            root, model_type_dir, model_type, method_dir, task_clean, run_id
        )


class RunDirectoryManager:
    """Shared run identifier and local paths for results and checkpoints."""

    def __init__(
        self,
        results_root: str,
        weights_root: str,
        model_name: str,
        model_type: str,
        method: str,
        task: str,
        descriptor: str = "",
        run_id: Optional[str] = None,
    ):
        if run_id is None:
            run_id = get_now_string()

        self.run_id = run_id
        self.model_name = model_name
        self.model_type = model_type
        self.method = method
        self.task = task
        self.descriptor = descriptor

        self._results_dir = build_run_dir(
            results_root, model_name, model_type, method, task, descriptor, run_id
        )
        self._weights_dir = build_run_dir(
            weights_root, model_name, model_type, method, task, descriptor, run_id
        )

    @property
    def results_dir(self) -> str:
        """Full path to this run's Results directory."""
        return self._results_dir

    @property
    def weights_dir(self) -> str:
        """Full path to this run's Weights directory."""
        return self._weights_dir

    @property
    def train_dir(self) -> str:
        """Training outputs: logs, curves, tensorboard."""
        return os.path.join(self._results_dir, "train")

    def create_results_dirs(self) -> None:
        """Create the Results directory tree."""
        os.makedirs(self._results_dir, exist_ok=True)

    def create_train_dirs(self) -> None:
        """Create train/ sub-directory."""
        os.makedirs(self.train_dir, exist_ok=True)

    def create_weights_dirs(self) -> None:
        """Create the Weights directory tree."""
        os.makedirs(self._weights_dir, exist_ok=True)

    def create_all(self) -> None:
        """Create the full directory tree for a new training run."""
        self.create_results_dirs()
        self.create_train_dirs()
        self.create_weights_dirs()

    def config_path(self) -> str:
        """Path to the run-level config.yaml in Results."""
        return os.path.join(self._results_dir, "config.yaml")

    def best_model_path(self) -> str:
        """Path to best model checkpoint in Weights."""
        return os.path.join(self._weights_dir, "best_model.pt")

    def checkpoint_path(self, step: int) -> str:
        """Path to a step-specific checkpoint."""
        return os.path.join(self._weights_dir, f"checkpoint-{step}")

    def __repr__(self) -> str:
        return (
            f"RunDirectoryManager(\n"
            f"  run_id={self.run_id}\n"
            f"  results={self._results_dir}\n"
            f"  weights={self._weights_dir}\n"
            f")"
        )
