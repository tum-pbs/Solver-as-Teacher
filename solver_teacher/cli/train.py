"""Train SaT-0 (with its SFT warm-up) from packaged method/model/task recipes."""

import argparse
import gc
import logging
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--method", choices=["sat0_3d"])
    source.add_argument(
        "--config", type=Path, help="Saved or custom YAML configuration"
    )
    parser.add_argument("--model", help="Student profile in configs/models.yaml")
    parser.add_argument("--task", help="PDE task in configs/tasks.yaml")
    parser.add_argument("--solver", choices=["exponax"])
    parser.add_argument(
        "--gpu", help="CUDA_VISIBLE_DEVICES for a single-process launch"
    )
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and print configuration without training",
    )
    args = parser.parse_args()
    if args.config and (args.model or args.task or args.solver):
        parser.error(
            "Use --set to override a saved --config; --model/--task/--solver accompany --method"
        )
    return args


def load_datasets(config):
    import torch
    from solver_teacher.data import build_trajectory_dataset, load_eval_tensor

    if not config.train_data_path or not Path(config.train_data_path).is_file():
        raise FileNotFoundError(f"Training data not found: {config.train_data_path!r}")
    unroll = config.rollout_horizon_max if config.phase == "sft" else 1
    unroll = config.dataset_unroll_steps or unroll
    train = build_trajectory_dataset(
        config.train_data_path,
        unroll_steps=unroll,
        pad_channels=config.pad_channels,
    )
    if len(train) < config.batch_size and (
        config.phase == "sat" or config.sft_drop_last
    ):
        raise ValueError(
            "Training set has fewer windows than batch_size; reduce batch_size"
        )
    if not len(train):
        raise ValueError("Training set has no usable trajectory windows")
    evaluation = None
    if config.eval_data_path:
        if not Path(config.eval_data_path).is_file():
            raise FileNotFoundError(
                f"Evaluation data not found: {config.eval_data_path!r}"
            )
        evaluation = load_eval_tensor(config.eval_data_path)
        if 0 < evaluation.shape[2] < config.pad_channels:
            shape = list(evaluation.shape)
            shape[2] = config.pad_channels - evaluation.shape[2]
            evaluation = torch.cat([evaluation, evaluation.new_zeros(shape)], dim=2)
    return train, evaluation


def run_phase(config):
    import torch
    from solver_teacher.models import build_model
    from solver_teacher.solvers.factory import build_solver
    from solver_teacher.losses import build_loss
    from solver_teacher.trainer import SaTTrainer
    from solver_teacher.trainer.callbacks import build_callbacks

    if torch.cuda.is_available() and "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    train_data, eval_data = load_datasets(config)
    model = build_model(config)
    solver = build_solver(config)
    trainer = SaTTrainer(
        config,
        model,
        solver=solver,
        loss_fn=build_loss(config),
        train_dataset=train_data,
        eval_dataset=eval_data,
        callbacks=build_callbacks(config),
    )
    try:
        trainer.train()
        if trainer.stop_reason and any(
            word in trainer.stop_reason.lower() for word in ("nan", "inf", "diverg")
        ):
            raise RuntimeError(f"Training diverged: {trainer.stop_reason}")
        trainer.save_checkpoint()
        trainer.accelerator.wait_for_everyone()
        checkpoint = (
            Path(trainer.run_manager.weights_dir) / f"checkpoint-{trainer.global_step}"
        )
        logging.info("Checkpoint: %s", checkpoint)
        return str(checkpoint)
    finally:
        if trainer.solver_pool is not None:
            trainer.solver_pool.shutdown()
        if solver is not None and hasattr(solver, "close"):
            solver.close()
        trainer.accelerator.free_memory()
        del trainer, model, solver
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    args = parse_args()
    if args.gpu and "LOCAL_RANK" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import yaml
    from accelerate.utils import set_seed
    from solver_teacher.trainer import SaTConfig

    if args.config:
        config = SaTConfig.from_yaml(str(args.config), set_overrides=args.set)
    else:
        recipe = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "methods"
            / (args.method + ".yaml")
        )
        config = SaTConfig.from_composition(
            str(recipe),
            model_profile=args.model,
            task=args.task,
            solver=args.solver,
            set_overrides=args.set,
        )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.dry_run:
        print(yaml.safe_dump(config.to_dict(), sort_keys=False))
        return
    # Initialize distributed state before broadcasting the shared run identifier.
    from accelerate.state import PartialState

    state = PartialState()
    if state.num_processes > 1:
        from accelerate.utils import broadcast_object_list

        config.run_id = broadcast_object_list(
            [config.run_id if state.is_main_process else None]
        )[0]
    set_seed(config.seed)
    if (
        config.warmup_phase
        and config.warmup_phase.get("num_epochs", 0) > 0
        and not config.resume
    ):
        warmup = config.build_warmup_config(run_id=config.run_id + "-warmup")
        config.model_checkpoint = run_phase(warmup)
        from accelerate.state import AcceleratorState

        AcceleratorState._reset_state()
        set_seed(config.seed)
    run_phase(config)


if __name__ == "__main__":
    main()
