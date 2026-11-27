from typing import Optional, Dict, Any


def macro_dt_from_solver_config(
    solver_config: Optional[Dict[str, Any]], default: float = 1.0
) -> float:
    """The block time step recorded in ``solver_config``."""
    sc = solver_config or {}
    for key in ("dt", "macro_dt", "nominal_dt"):
        if sc.get(key) is not None:
            return float(sc[key])
    return float(default)
