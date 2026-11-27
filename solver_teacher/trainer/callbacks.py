"""Callback system for SaTTrainer.

Provides hook-based extensibility for logging, checkpointing, early stopping,
and NaN detection.
"""

from __future__ import annotations

import os
import math
import logging
from typing import Optional, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from .trainer import SaTTrainer

logger = logging.getLogger(__name__)


class SaTCallback:
    """Base callback class. Override methods to hook into training events.

    All methods receive the trainer instance as first argument, providing
    access to model, config, state, and other components.
    """

    def on_train_begin(self, trainer: "SaTTrainer", **kwargs):
        """Called at the start of training (after all setup)."""
        pass

    def on_train_end(self, trainer: "SaTTrainer", **kwargs):
        """Called at the end of training."""
        pass

    def on_epoch_begin(self, trainer: "SaTTrainer", epoch: int = 0, **kwargs):
        """Called at the start of each epoch (SFT) or iteration (SaT)."""
        pass

    def on_epoch_end(
        self,
        trainer: "SaTTrainer",
        epoch: int = 0,
        metrics: Optional[Dict] = None,
        **kwargs,
    ):
        """Called at the end of each epoch/iteration with computed metrics."""
        pass

    def on_rollout_end(
        self, trainer: "SaTTrainer", trajectory=None, horizon: int = 0, **kwargs
    ):
        """Called after generating an on-policy rollout."""
        pass

    def on_evaluate(
        self, trainer: "SaTTrainer", metrics: Optional[Dict] = None, **kwargs
    ):
        """Called after evaluation with eval metrics."""
        pass

    def on_save(self, trainer: "SaTTrainer", checkpoint_path: str = "", **kwargs):
        """Called after saving a checkpoint."""
        pass

    def on_log(self, trainer: "SaTTrainer", logs: Optional[Dict] = None, **kwargs):
        """Called on each logging step."""
        pass


class LoggingCallback(SaTCallback):
    """Logs metrics to WandB or TensorBoard."""

    def __init__(self):
        self._wandb = None
        self._tb_writer = None

    def on_train_begin(self, trainer: "SaTTrainer", **kwargs):
        report_to = trainer.config.report_to

        if report_to == "wandb":
            try:
                import wandb

                if not wandb.run:
                    wandb.init(
                        project="solver-teacher",
                        name=trainer.config.run_name,
                        config=trainer.config.to_dict(),
                    )
                self._wandb = wandb
                logger.info("WandB logging initialized")
            except ImportError:
                logger.warning("wandb not installed. Falling back to console logging.")

        elif report_to == "tensorboard":
            try:
                from torch.utils.tensorboard import SummaryWriter

                if hasattr(trainer, "run_manager"):
                    log_dir = os.path.join(trainer.run_manager.train_dir, "tensorboard")
                else:
                    log_dir = os.path.join(trainer.config.output_dir, "tensorboard")
                self._tb_writer = SummaryWriter(log_dir)
                logger.info(f"TensorBoard logging to {log_dir}")
            except ImportError:
                logger.warning("tensorboard not installed.")

    def on_log(self, trainer: "SaTTrainer", logs: Optional[Dict] = None, **kwargs):
        if logs is None:
            return

        step = trainer.global_step

        if self._wandb is not None:
            self._wandb.log(logs, step=step)
        elif self._tb_writer is not None:
            for k, v in logs.items():
                if isinstance(v, (int, float)):
                    self._tb_writer.add_scalar(k, v, step)

    def on_train_end(self, trainer: "SaTTrainer", **kwargs):
        if self._wandb is not None:
            self._wandb.finish()
        if self._tb_writer is not None:
            self._tb_writer.close()


class CheckpointCallback(SaTCallback):
    """Saves checkpoints at regular intervals and monitors best metric.

    Features:
    - Per-step periodic saving every `save_steps` (via on_log)
    - Best-metric monitoring (saves best_model.pt)
    - Keeps only `save_total_limit` most recent checkpoints
    """

    def __init__(self):
        self.best_metric_value = float("inf")
        self.saved_checkpoints: list[str] = []
        self._last_save_step = -1

    def on_log(self, trainer: "SaTTrainer", logs: Optional[Dict] = None, **kwargs):
        """Periodic checkpoint saving — fires every training step."""
        step = trainer.global_step
        if (
            trainer.config.save_steps > 0
            and step > 0
            and step % trainer.config.save_steps == 0
            and step != self._last_save_step
        ):
            self._last_save_step = step
            if hasattr(trainer, "run_manager"):
                path = trainer.run_manager.checkpoint_path(step)
            else:
                path = os.path.join(
                    trainer.config.output_dir,
                    f"checkpoint-{step}",
                )
            trainer.save_checkpoint(path)
            self._manage_checkpoint_limit(trainer, path)

    def on_evaluate(
        self, trainer: "SaTTrainer", metrics: Optional[Dict] = None, **kwargs
    ):
        if metrics is None:
            return

        metric_key = trainer.config.save_best_metric
        if metric_key is None and metrics:
            metric_key = next(iter(metrics.keys()))
            logger.info(
                f"Auto-selected '{metric_key}' for best model tracking (save_best_metric not configured)"
            )

        if metric_key and metric_key not in metrics:
            logger.warning(
                f"save_best_metric='{metric_key}' is not among the metrics this "
                f"evaluation produced ({sorted(metrics)}); no best model will be "
                f"saved. Check eval_metrics / eval_horizons, or unset "
                f"save_best_metric to auto-select."
            )

        if metric_key and metric_key in metrics:
            current = metrics[metric_key]
            if current < self.best_metric_value:
                self.best_metric_value = current
                if hasattr(trainer, "run_manager"):
                    trainer.save_best_model()
                    best_path = trainer.run_manager.weights_dir
                else:
                    best_path = os.path.join(
                        trainer.config.output_dir, "checkpoint-best"
                    )
                    trainer.save_model(best_path)
                logger.info(
                    f"New best {metric_key}: {current:.6f} (saved to {best_path})"
                )

    def _manage_checkpoint_limit(self, trainer: "SaTTrainer", new_path: str):
        """Remove oldest checkpoints beyond save_total_limit."""
        self.saved_checkpoints.append(new_path)
        limit = trainer.config.save_total_limit
        if hasattr(trainer, "run_manager"):
            protected_path = os.path.dirname(trainer.run_manager.best_model_path())
        else:
            protected_path = os.path.join(trainer.config.output_dir, "checkpoint-best")
        if limit > 0 and len(self.saved_checkpoints) > limit:
            oldest = self.saved_checkpoints.pop(0)
            if os.path.exists(oldest) and oldest != protected_path:
                import shutil

                shutil.rmtree(oldest, ignore_errors=True)
                logger.info(f"Removed old checkpoint: {oldest}")


class EarlyStoppingCallback(SaTCallback):
    """Stop training if the monitored metric doesn't improve for N eval rounds."""

    def __init__(self, patience: int = 10, metric: str = "eval_medium_rmse"):
        self.patience = patience
        self.metric = metric
        self.best = float("inf")
        self.counter = 0

    def on_evaluate(
        self, trainer: "SaTTrainer", metrics: Optional[Dict] = None, **kwargs
    ):
        if metrics is None:
            return
        if self.metric in metrics:
            current = metrics[self.metric]
            if current < self.best:
                self.best = current
                self.counter = 0
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    logger.info(
                        f"Early stopping: {self.metric} hasn't improved for "
                        f"{self.patience} evaluations. Best: {self.best:.6f}"
                    )
                    trainer.should_stop = True


class NaNDetectionCallback(SaTCallback):
    """Detect NaN/Inf losses and stop training early.

    Critical for PDE rollouts which can diverge (blow up) when the FM
    makes poor predictions, especially in chaotic regimes.
    """

    def on_log(self, trainer: "SaTTrainer", logs: Optional[Dict] = None, **kwargs):
        if logs is None:
            return

        on_policy_key = f"{trainer.config.on_policy_phase}/total"
        for key in (on_policy_key, "sft/loss"):
            if key in logs:
                value = logs[key]
                if isinstance(value, (int, float)) and (
                    math.isnan(value) or math.isinf(value)
                ):
                    logger.error(
                        f"NaN/Inf detected in {key}={value} at step "
                        f"{trainer.global_step}. Stopping training."
                    )
                    trainer.should_stop = True
                    # Makes the run exit non-zero instead of looking like a clean stop.
                    trainer.stop_reason = (
                        f"nan_detected:{key}={value}@step{trainer.global_step}"
                    )
                    return


class TrainingCurvesCallback(SaTCallback):
    """Save ``training_curves.png`` into the train directory.

    A vertically stacked plot of the loss, learning-rate schedule, output norm
    and rollout horizon is regenerated at the end of every epoch and once more
    at the end of training.

    The callback reads data directly from ``trainer.log_history`` which is
    a ``defaultdict(list)`` populated by :meth:`SaTTrainer._log_metrics`.
    """

    def __init__(self, plot_every: int = 1):
        self.plot_every = max(plot_every, 1)
        self._epoch_counter = 0

    @staticmethod
    def _get_save_path(trainer: "SaTTrainer") -> str:
        if hasattr(trainer, "run_manager"):
            return os.path.join(trainer.run_manager.train_dir, "training_curves.png")
        return os.path.join(trainer.config.output_dir, "training_curves.png")

    @staticmethod
    def _extract_series(trainer: "SaTTrainer"):
        """Extract loss / lr / norm lists from ``trainer.log_history``."""
        h = trainer.log_history
        op = trainer.config.on_policy_phase

        # Prefer the on-policy series; fall back to SFT.
        train_losses = h.get(f"{op}/total", []) or h.get("sft/loss", [])
        learning_rates = h.get(f"{op}/lr", []) or h.get("sft/lr", [])

        # Validation curve: RMSE at the median evaluation horizon.
        valid_losses = []
        rmse_keys = sorted(
            [k for k in h if k.startswith("eval_") and k.endswith("_rmse")],
            key=lambda k: int(k.split("_")[1]),
        )
        if rmse_keys:
            mid_key = rmse_keys[len(rmse_keys) // 2]
            valid_losses = h.get(mid_key, [])

        output_norms = h.get(f"{op}/output_norm", []) or h.get("sft/output_norm", [])
        rollout_horizons = h.get(f"{op}/horizon", []) or h.get(
            "sft/rollout_horizon", []
        )

        return (
            train_losses,
            valid_losses,
            learning_rates,
            output_norms,
            rollout_horizons,
        )

    def _plot(self, trainer: "SaTTrainer"):
        from solver_teacher.visualization.plotting import plot_training_curves

        train_losses, valid_losses, learning_rates, output_norms, rollout_horizons = (
            self._extract_series(trainer)
        )
        if not train_losses:
            return

        plot_training_curves(
            train_losses=train_losses,
            valid_losses=valid_losses if valid_losses else None,
            learning_rates=learning_rates if learning_rates else None,
            output_norms=output_norms if output_norms else None,
            rollout_horizons=rollout_horizons if rollout_horizons else None,
            save_path=self._get_save_path(trainer),
            title_prefix=f"{trainer.config.method_label} ",
        )

    def on_epoch_end(
        self, trainer: "SaTTrainer", epoch: int = 0, metrics=None, **kwargs
    ):
        self._epoch_counter += 1
        if self._epoch_counter % self.plot_every == 0:
            try:
                self._plot(trainer)
            except Exception as exc:  # never crash training for a plot
                logger.warning(f"TrainingCurvesCallback: {exc}")

    def on_train_end(self, trainer: "SaTTrainer", **kwargs):
        try:
            self._plot(trainer)
            logger.info(f"Training curves saved to {self._get_save_path(trainer)}")
        except Exception as exc:
            logger.warning(f"TrainingCurvesCallback: {exc}")


class FramePlotCallback(SaTCallback):
    """Save frame-comparison plots at the end of each epoch.

    Generates [Reference | Prediction | Difference] panels for a single
    trajectory from the training and validation splits.  Images are saved
    under the train directory::

        {train_dir}/image/train/epoch_{epoch:03d}/step_{s:03d}.png
        {train_dir}/image/valid/epoch_{epoch:03d}/step_{s:03d}.png

    Args:
        plot_every: Save frame plots every N epochs (default 1). ``0`` keeps
            only the end-of-training snapshot; see :func:`build_callbacks`.
        num_steps: Number of autoregressive rollout steps for the
            frame plot (default 10).
        frame_interval: Save a frame comparison every N rollout steps
            (default 5).
        dpi: Figure resolution for saved images (default 50).
    """

    def __init__(
        self,
        plot_every: int = 1,
        num_steps: int = 10,
        frame_interval: int = 5,
        dpi: int = 50,
    ):
        self.set_cadence(plot_every)
        self.num_steps = num_steps
        self.frame_interval = frame_interval
        self.dpi = dpi
        self._epoch_counter = 0

    def set_cadence(self, plot_every: int) -> None:
        """Apply a ``frame_plot_every`` value; ``0`` disables per-epoch plots."""
        self.per_epoch = plot_every > 0
        self.plot_every = max(plot_every, 1)

    @staticmethod
    def _get_image_dir(trainer: "SaTTrainer", split: str) -> str:
        """Return e.g. ``{train_dir}/image/train`` or ``{train_dir}/image/valid``."""
        if hasattr(trainer, "run_manager"):
            base = trainer.run_manager.train_dir
        else:
            base = trainer.config.output_dir
        return os.path.join(base, "image", split)

    @staticmethod
    def _get_eval_tensor(trainer: "SaTTrainer"):
        """Extract a [N, T, C, *spatial] tensor from the eval dataset."""
        ds = trainer.eval_dataset
        if ds is None:
            return None
        import torch

        if isinstance(ds, torch.Tensor):
            return ds
        if hasattr(ds, "data"):
            d = ds.data
            return d if isinstance(d, torch.Tensor) else torch.as_tensor(d)
        return None

    def _plot_split(
        self,
        trainer: "SaTTrainer",
        split: str,
        epoch: int,
    ) -> None:
        """Run a short rollout on one sample and save frame plots.

        For ``split="train"`` the data comes from ``trainer.train_dataset``
        (``TrajectorySliceDataset`` returning ``(ic, ref_rollout)``).
        For ``split="valid"`` the data comes from ``trainer.eval_dataset``
        (raw ``[N, T, C, *spatial]`` tensor).

        When the trainer has a teacher solver (SaT training), the teacher's
        autoregressive rollout is also generated and shown in the frame plots.
        """
        import torch
        from solver_teacher.visualization.plotting import plot_frame_comparison

        device = trainer.accelerator.device
        model = trainer.accelerator.unwrap_model(trainer.model)
        model.eval()

        if split == "train":
            ds = trainer.train_dataset
            if ds is None:
                return
            ic, ref_rollout = ds[0]
            if not isinstance(ic, torch.Tensor):
                ic = torch.as_tensor(ic)
            if not isinstance(ref_rollout, torch.Tensor):
                ref_rollout = torch.as_tensor(ref_rollout)
            ic = ic.unsqueeze(0)  # [1, C, *spatial]
            ref_rollout = ref_rollout.unsqueeze(0)  # [1, S, C, *spatial]
        else:
            eval_data = self._get_eval_tensor(trainer)
            if eval_data is None:
                return
            ic = eval_data[0:1, 0]  # [1, C, *spatial]
            ref_rollout = eval_data[0:1, 1:]  # [1, T-1, C, *spatial]

        ic = ic.to(device)
        num_ref = ref_rollout.shape[1]
        num_steps = min(self.num_steps, num_ref)

        preds = []
        u = ic
        with torch.no_grad():
            for _ in range(num_steps):
                u = model(u)
                preds.append(u.cpu())
        preds = torch.stack(preds, dim=1)  # [1, num_steps, C, *spatial]

        teacher_preds = None
        has_teacher = trainer.solver is not None and trainer.config.phase in ("sat",)
        if has_teacher:
            teacher_frames = []
            u_t = ic
            with torch.no_grad():
                for _ in range(num_steps):
                    if (
                        hasattr(trainer.solver, "step_batch")
                        and trainer.solver.supports_batch
                    ):
                        u_t = trainer.solver.step_batch(u_t)
                    else:
                        u_t = trainer.solver.step(u_t.squeeze(0)).unsqueeze(0)
                    teacher_frames.append(u_t.cpu())
            teacher_preds = torch.stack(
                teacher_frames, dim=1
            )  # [1, num_steps, C, *spatial]

        model.train()

        epoch_dir = os.path.join(
            self._get_image_dir(trainer, split),
            f"epoch_{epoch:03d}",
        )
        os.makedirs(epoch_dir, exist_ok=True)

        traj_idx = 0
        steps_to_plot = list(range(0, num_steps, self.frame_interval))
        if 0 not in steps_to_plot:
            steps_to_plot.insert(0, 0)
        if (num_steps - 1) not in steps_to_plot and num_steps > 1:
            steps_to_plot.append(num_steps - 1)
        steps_to_plot = sorted(set(steps_to_plot))

        title_prefix = "Train " if split == "train" else "Valid "
        for s in steps_to_plot:
            ref_frame = ref_rollout[traj_idx, s].numpy()  # [C, *spatial]
            pred_frame = preds[traj_idx, s].numpy()  # [C, *spatial]
            teacher_frame = (
                teacher_preds[traj_idx, s].numpy()
                if teacher_preds is not None
                else None
            )
            save_path = os.path.join(epoch_dir, f"step_{s + 1:03d}.png")
            plot_frame_comparison(
                ref_frame,
                pred_frame,
                step_idx=s + 1,
                save_path=save_path,
                dpi=self.dpi,
                title_prefix=f"{title_prefix}Epoch {epoch} — ",
                teacher_prediction=teacher_frame,
            )

    def on_epoch_end(
        self, trainer: "SaTTrainer", epoch: int = 0, metrics=None, **kwargs
    ):
        if not self.per_epoch:
            return
        self._epoch_counter += 1
        if self._epoch_counter % self.plot_every != 0:
            return
        if not trainer.accelerator.is_main_process:
            return
        try:
            self._plot_split(trainer, "train", epoch)
            self._plot_split(trainer, "valid", epoch)
            logger.info(
                f"FramePlotCallback: saved frame plots for epoch {epoch} → "
                f"{self._get_image_dir(trainer, 'train')}, "
                f"{self._get_image_dir(trainer, 'valid')}"
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            # Never let a plot crash training. BaseException is needed because
            # a panic in the Rust-based 3D renderer (vape4d) is raised as
            # pyo3_runtime.PanicException, which is not an Exception subclass.
            logger.warning(f"FramePlotCallback: {type(exc).__name__}: {exc}")

    def on_train_end(self, trainer: "SaTTrainer", **kwargs):
        """Final frame plot at the end of training."""
        if not trainer.accelerator.is_main_process:
            return
        try:
            epoch = trainer.current_epoch
            self._plot_split(trainer, "train", epoch)
            self._plot_split(trainer, "valid", epoch)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # see on_epoch_end
            logger.warning(
                f"FramePlotCallback (train_end): {type(exc).__name__}: {exc}"
            )


CALLBACK_REGISTRY = {
    "logging": LoggingCallback,
    "checkpoint": CheckpointCallback,
    "early_stopping": EarlyStoppingCallback,
    "nan_detection": NaNDetectionCallback,
    "training_curves": TrainingCurvesCallback,
    "frame_plot": FramePlotCallback,
}


def build_callbacks(config) -> list[SaTCallback]:
    """Instantiate callbacks from config.callbacks list.

    Args:
        config: SaTConfig with callbacks field listing callback names.

    Returns:
        List of SaTCallback instances.
    """
    # An explicitly empty list disables all callbacks, including plots.
    if not config.callbacks:
        return []

    callbacks = []
    for name in config.callbacks:
        if name in CALLBACK_REGISTRY:
            cb_cls = CALLBACK_REGISTRY[name]
            if name == "early_stopping":
                cb = cb_cls(
                    patience=config.early_stopping_patience,
                    metric=config.early_stopping_metric,
                )
            else:
                cb = cb_cls()
            callbacks.append(cb)
        else:
            logger.warning(f"Unknown callback: {name}")

    if not any(isinstance(cb, TrainingCurvesCallback) for cb in callbacks):
        callbacks.append(TrainingCurvesCallback())

    # frame_plot_every: > 0 plots every N epochs plus a final snapshot,
    # 0 plots only the final snapshot, < 0 disables frame plots.
    every = getattr(config, "frame_plot_every", 1)
    existing = [cb for cb in callbacks if isinstance(cb, FramePlotCallback)]
    if every < 0:
        callbacks = [cb for cb in callbacks if not isinstance(cb, FramePlotCallback)]
    elif existing:
        for cb in existing:
            cb.set_cadence(every)
    else:
        callbacks.append(FramePlotCallback(plot_every=every))

    return callbacks
