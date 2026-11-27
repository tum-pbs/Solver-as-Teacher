"""Model profile registry.

Loads ``configs/models.yaml`` and resolves a model profile name into
concrete fields: model_name, model_type, model_config, peft_strategy,
peft_config and warmup_defaults. Used by ``SaTConfig.from_composition()``
for the ``--model`` CLI argument.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Dict, Optional

import yaml

logger = logging.getLogger(__name__)

_REGISTRY_CACHE: Optional[Dict[str, dict]] = None
_REGISTRY_PATH: Optional[str] = None


def _find_models_yaml() -> str:
    """Locate configs/models.yaml relative to the project root."""
    here = Path(__file__).resolve().parent
    candidates = [
        here / "configs" / "models.yaml",
        Path.cwd() / "configs" / "models.yaml",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    raise FileNotFoundError(
        f"Cannot find configs/models.yaml. Searched: {[str(c) for c in candidates]}"
    )


def load_model_registry(path: Optional[str] = None) -> Dict[str, dict]:
    """Load and cache the model registry from models.yaml.

    Args:
        path: Optional explicit path to models.yaml. If None, auto-detected.

    Returns:
        Dict mapping model profile names to their configuration dicts.
    """
    global _REGISTRY_CACHE, _REGISTRY_PATH
    resolved = path or _find_models_yaml()
    if _REGISTRY_CACHE is not None and _REGISTRY_PATH == resolved:
        return _REGISTRY_CACHE
    with open(resolved) as f:
        registry = yaml.safe_load(f) or {}
    _REGISTRY_CACHE = registry
    _REGISTRY_PATH = resolved
    logger.debug(f"Loaded model registry from {resolved}: {len(registry)} profiles")
    return registry


def get_model_info(profile_name: str, path: Optional[str] = None) -> dict:
    """Look up a single model profile by name.

    Args:
        profile_name: Profile name key (e.g. ``p3d_s``).
        path: Optional explicit path to models.yaml.

    Returns:
        Deep copy of the profile dict.

    Raises:
        KeyError: If profile_name is not in the registry.
    """
    registry = load_model_registry(path)
    if profile_name not in registry:
        available = sorted(registry.keys())
        raise KeyError(
            f"Unknown model profile '{profile_name}'. Available: {available}"
        )
    return copy.deepcopy(registry[profile_name])
