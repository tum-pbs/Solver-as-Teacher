"""PDE task registry.

Loads ``configs/tasks.yaml`` and resolves a ``task`` name into concrete
fields: data paths, solver_pde_type, pde_class_idx, pad_channels and model
channel settings. ``solver_config`` is loaded separately from the data's
companion JSON by ``SaTConfig._resolve_solver_config_from_data()``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import yaml

logger = logging.getLogger(__name__)

_REGISTRY_CACHE: Optional[Dict[str, dict]] = None
_REGISTRY_PATH: Optional[str] = None


def _find_tasks_yaml() -> str:
    """Locate configs/tasks.yaml relative to the project root."""
    here = Path(__file__).resolve().parent
    candidates = [
        here / "configs" / "tasks.yaml",
        Path.cwd() / "configs" / "tasks.yaml",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    raise FileNotFoundError(
        f"Cannot find configs/tasks.yaml. Searched: {[str(c) for c in candidates]}"
    )


def load_task_registry(path: Optional[str] = None) -> Dict[str, dict]:
    """Load and cache the task registry from tasks.yaml.

    Args:
        path: Optional explicit path to tasks.yaml. If None, auto-detected.

    Returns:
        Dict mapping task names to their configuration dicts.
    """
    global _REGISTRY_CACHE, _REGISTRY_PATH
    resolved = path or _find_tasks_yaml()
    if _REGISTRY_CACHE is not None and _REGISTRY_PATH == resolved:
        return _REGISTRY_CACHE
    with open(resolved) as f:
        registry = yaml.safe_load(f) or {}
    _REGISTRY_CACHE = registry
    _REGISTRY_PATH = resolved
    logger.debug(f"Loaded task registry from {resolved}: {len(registry)} tasks")
    return registry


def get_task_info(task_name: str, path: Optional[str] = None) -> dict:
    """Look up a single task by name.

    Args:
        task_name: Task name key (e.g. ``kf3d``).
        path: Optional explicit path to tasks.yaml.

    Returns:
        Dict of task-specific fields.

    Raises:
        KeyError: If task_name is not in the registry.
    """
    registry = load_task_registry(path)
    if task_name not in registry:
        available = sorted(registry.keys())
        raise KeyError(f"Unknown task '{task_name}'. Available: {available}")
    return dict(registry[task_name])


def resolve_task(config):
    """Fill unspecified task fields and adapt model channel/spatial dimensions."""
    if not config.task:
        return
    info = get_task_info(config.task)
    defaults = {
        "solver_pde_type": "phy_kolm_flow",
        "pde_class_idx": 0,
        "train_data_path": "",
        "eval_data_path": "",
        "pad_channels": 0,
        "num_spatial_dims": 2,
        "solver_type": "exponax",
        "loss_channel_weights": None,
        "save_best_metric": None,
    }
    for key, default in defaults.items():
        if key in info and getattr(config, key) == default:
            setattr(config, key, info[key])
    config.model_config.setdefault("sample_size", info["sample_size"])
    channels = info.get("pad_channels") or info.get("num_channels", 1)
    for key in ("in_channels", "out_channels", "num_channels", "num_out_channels"):
        if config.model_config.get(key) == 2:
            config.model_config[key] = channels
    for key in ("sample_size", "img_size"):
        if config.model_config.get(key) == 160:
            config.model_config[key] = info["sample_size"]
    if "solver_config" in info:
        config.solver_config = {**info["solver_config"], **config.solver_config}
