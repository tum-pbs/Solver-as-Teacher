"""Generate new 3D Kolmogorov-flow (KF3D) trajectories with the installed Exponax.

Use sat-download-data for the released data. The generated trajectories are not
identical to it; the solver version and parameters are saved next to them.
"""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path


def main():
    from solver_teacher.task_registry import load_task_registry

    tasks = load_task_registry()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(tasks))
    parser.add_argument("--list", action="store_true")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--cpu", action="store_true")
    device.add_argument("--gpu", help="CUDA device to use; default is CPU")
    parser.add_argument(
        "--output", type=Path, default=Path("Dataset/apebench-scraped/data")
    )
    parser.add_argument("--num_train", type=int, default=50)
    parser.add_argument("--num_val", type=int, default=5)
    parser.add_argument("--num_test", type=int, default=10)
    parser.add_argument("--train_horizon", type=int, default=50)
    parser.add_argument(
        "--val_horizon",
        type=int,
        default=50,
        help="Must cover the longest eval_horizons entry (50 in the packaged recipes)",
    )
    parser.add_argument("--test_horizon", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.list:
        for name, task in tasks.items():
            print(f"{name}: {task['label']}")
        return
    if not args.task:
        parser.error("--task is required unless --list is used")
    if (
        min(
            args.num_train,
            args.num_val,
            args.num_test,
            args.train_horizon,
            args.val_horizon,
            args.test_horizon,
        )
        < 1
    ):
        parser.error("Sample counts and horizons must be positive")
    os.environ["JAX_PLATFORMS"] = "cuda" if args.gpu is not None else "cpu"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import equinox as eqx
    import exponax as ex
    import jax
    import jax.numpy as jnp
    import numpy as np
    from solver_teacher.solvers.exponax_wrapper import (
        SCENARIO_DEFAULTS,
        _build_stepper_exponax,
    )

    task = tasks[args.task]
    scenario = task["solver_pde_type"]
    dims = task.get("num_spatial_dims", 2)
    points = task["sample_size"]
    physics = {
        **SCENARIO_DEFAULTS[scenario],
        "num_spatial_dims": dims,
        "num_points": points,
    }
    stepper, channels = _build_stepper_exponax(scenario, physics)
    stepper = eqx.filter_jit(stepper)
    ic = ex.ic.RandomTruncatedFourierSeries(
        num_spatial_dims=dims, cutoff=5, max_one=True
    )
    warmup = 200
    prefix = Path(task["train_data_path"]).name.removesuffix("_train.npy")
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [
        args.output / (prefix + suffix)
        for suffix in ("_train.npy", "_val.npy", "_test.npy", ".json")
    ]
    if any(p.exists() for p in paths):
        raise FileExistsError(
            "Dataset already exists; use a different --output directory"
        )
    shapes = {}
    for split, count, horizon, seed_offset in [
        ("train", args.num_train, args.train_horizon, 0),
        ("val", args.num_val, args.val_horizon, 20000),
        ("test", args.num_test, args.test_horizon, 10000),
    ]:
        path = args.output / (prefix + "_" + split + ".npy")
        shape = (count, horizon + 1, channels) + (points,) * dims
        archive = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float32, shape=shape
        )
        for i in range(count):
            keys = jax.random.split(
                jax.random.PRNGKey(args.seed + seed_offset + i), channels
            )
            state = jnp.concatenate(
                [ic(num_points=points, key=k) for k in keys], axis=0
            )
            if channels == 3:
                state = ex.spectral.make_incompressible(state)
            if warmup:
                state = ex.repeat(stepper, warmup)(state)
            trajectory = np.asarray(
                ex.rollout(stepper, horizon, include_init=True)(state)
            )
            if not np.isfinite(trajectory).all():
                raise RuntimeError(
                    f"Non-finite {split} trajectory {i}; generation stopped"
                )
            archive[i] = trajectory
            archive.flush()
        shapes[split] = list(shape)
        del archive
    metadata = {
        "solver_pde_type": scenario,
        "solver_config": physics,
        "exponax_generation": importlib.metadata.version("exponax"),
        "data_shape": shapes,
        "seed": args.seed,
        "val_seed_offset": 20000,
        "test_seed_offset": 10000,
        "warmup_steps": warmup,
        "ic_cutoff": 5,
        "generation_method": "direct_exponax",
    }
    paths[3].write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {args.task} trajectories and metadata in {args.output}")


if __name__ == "__main__":
    main()
