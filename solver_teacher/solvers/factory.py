"""Construct the Exponax numerical teacher."""


def build_solver(config):
    if config.phase == "sft":
        return None
    if config.solver_type == "exponax":
        from .exponax_wrapper import ExponaxSolver

        return ExponaxSolver.from_config(config)
    raise ValueError(f"Unknown numerical teacher: {config.solver_type!r}")
