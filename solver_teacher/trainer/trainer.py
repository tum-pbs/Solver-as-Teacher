"""SaTTrainer: Solver-as-Teacher (SaT-0) training and its SFT warm-up."""

from __future__ import annotations
import os
import math
import logging
import traceback
from collections import defaultdict
from typing import Optional, List, Dict, Any, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .config import SaTConfig
from .callbacks import SaTCallback

logger = logging.getLogger(__name__)


def _flush_all_loggers():
    """Force-flush all log handlers to ensure crash messages are persisted."""
    for handler in logging.root.handlers:
        handler.flush()
    for handler in logger.handlers:
        handler.flush()


class SaTTrainer:
    """Solver-as-Teacher Trainer for PDE Foundation Models.

    Args:
        config: Full experiment configuration.
        model: Student FM (nn.Module implementing PDEFoundationModel protocol).
        solver: Teacher solver (implementing PDESolver protocol).
        loss_fn: Composite loss module.
        train_dataset: Training dataset (TrajectorySliceDataset for SFT, IC dataset for SaT).
        eval_dataset: Evaluation dataset.
        callbacks: List of SaTCallback instances.
    """

    def __init__(
        self,
        config: SaTConfig,
        model: nn.Module,
        solver=None,
        loss_fn: Optional[nn.Module] = None,
        train_dataset=None,
        eval_dataset=None,
        callbacks: Optional[List[SaTCallback]] = None,
    ):
        self.config = config
        self.model = model
        self.solver = solver
        self.loss_fn = loss_fn
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.callbacks = callbacks or []
        self.global_step = 0
        self.current_epoch = 0
        self._resume_step = 0
        self._completed_sft_epochs = 0
        self._completed_on_policy_epochs = 0
        self.should_stop = False
        self.stop_reason: Optional[str] = None
        self.log_history: Dict[str, List[float]] = defaultdict(list)
        self._setup_accelerator()
        self._setup_curriculum()
        self._setup_optimizer()
        self._setup_replay_buffer()
        self._setup_run_directory()
        self._setup_solver_pool()
        self._setup_resume()

    def _setup_accelerator(self):
        """Initialize Accelerate with one process per device."""
        from accelerate import Accelerator
        from accelerate.utils import DistributedDataParallelKwargs

        self._setup_solver_platform()
        ddp = DistributedDataParallelKwargs(
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
        self.accelerator = Accelerator(
            mixed_precision=self.config.mixed_precision,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            kwargs_handlers=[ddp],
        )
        if self.config.peft_strategy == "lora":
            self._apply_lora()
        if self.config.gradient_checkpointing and hasattr(
            self.model, "gradient_checkpointing_enable"
        ):
            self.model.gradient_checkpointing_enable()
        logger.info(
            "Training on %s with %d process(es)",
            self.accelerator.device,
            self.accelerator.num_processes,
        )

    def _setup_solver_platform(self):
        """Set JAX platform based on solver_platform config.

        Must be called before any JAX import.
        - 'gpu': JAX_PLATFORMS=cuda  (solver runs on GPU for throughput)
        - 'cpu': JAX_PLATFORMS=cpu   (solver runs on CPU to save GPU memory)

        When using 'gpu', we also disable JAX memory pre-allocation to
        prevent GPU OOM from JAX+PyTorch memory contention.
        """
        if self.config.solver_type != "exponax":
            return
        platform = self.config.solver_platform
        if platform == "gpu":
            os.environ.setdefault("JAX_PLATFORMS", "cuda")
            os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
            os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.2")
            logger.info(
                f"JAX GPU mode: XLA_PYTHON_CLIENT_PREALLOCATE={os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')}, XLA_PYTHON_CLIENT_MEM_FRACTION={os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION')}"
            )
        elif platform == "cpu":
            os.environ["JAX_PLATFORMS"] = "cpu"
        else:
            os.environ.setdefault("JAX_PLATFORMS", "cuda")
        logger.info(
            f"Solver platform: {platform} (JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS', 'auto')})"
        )

    def _apply_lora(self):
        """Apply LoRA adapters to the student model.

        Two modes:
        1. Fresh LoRA: model_checkpoint is a base model dir → create new adapters
        2. Resume LoRA: model_checkpoint is a PEFT dir (has adapter_model.safetensors)
           → load existing adapters for continued training

        After LoRA is applied, any modules listed in the base model's
        ``UNFREEZE_AFTER_LORA`` attribute are explicitly unfrozen. This
        handles channel-replacement layers (e.g. input embeddings and
        output projections) that were randomly reinitialized and must
        be trainable, without relying on PEFT's ``modules_to_save``
        which does not save nested modules reliably.
        """
        adapter_path = self._get_lora_adapter_path()
        try:
            if adapter_path:
                from peft import PeftModel

                self.model = PeftModel.from_pretrained(
                    self.model, adapter_path, is_trainable=True
                )
                logger.info(f"Loaded LoRA adapters from {adapter_path}")
                self._load_extra_trainable(adapter_path)
            else:
                from peft import LoraConfig, get_peft_model

                peft_kwargs = dict(self.config.peft_config)
                peft_kwargs.pop("modules_to_save", None)
                lora_config = LoraConfig(**peft_kwargs)
                self.model = get_peft_model(self.model, lora_config)
                logger.info("Created fresh LoRA adapters")
            self._unfreeze_model_specific_layers()
            if self.accelerator.is_main_process:
                self.model.print_trainable_parameters()
        except ImportError:
            logger.warning("peft not installed. Falling back to full fine-tuning.")
            self.config.peft_strategy = "full"

    def _find_unfreeze_names(self):
        """Find UNFREEZE_AFTER_LORA from the base FM wrapper.

        Tries multiple traversal strategies because PEFT/Accelerate
        wrapping can change model attribute visibility depending on
        the internal state (e.g. after save_pretrained).

        Returns:
            list[str]: Substring patterns for extra-trainable params,
                or empty list if not applicable.
        """
        candidates = []
        try:
            base = self.accelerator.unwrap_model(self.model)
            while hasattr(base, "model"):
                base = base.model
            candidates.append(base)
        except Exception:
            pass
        try:
            base = self.accelerator.unwrap_model(self.model)
            if hasattr(base, "base_model"):
                bm = base.base_model
                while hasattr(bm, "model"):
                    bm = bm.model
                candidates.append(bm)
        except Exception:
            pass
        try:
            base = self.model
            while hasattr(base, "model"):
                base = base.model
            candidates.append(base)
        except Exception:
            pass
        for c in candidates:
            names = getattr(c, "UNFREEZE_AFTER_LORA", [])
            if names:
                return list(names)
        return []

    def _save_extra_trainable(self, path: str):
        """Save non-LoRA trainable parameters (channel-replacement layers).

        PEFT's save_pretrained only saves LoRA adapter weights.
        Manually unfrozen layers (e.g. replaced embeddings or projections)
        must be saved separately so they survive checkpoint reload.

        Uses multiple model access strategies to be robust against
        PEFT internal state changes after save_pretrained().
        """
        unfreeze_names = self._find_unfreeze_names()
        if not unfreeze_names:
            if not getattr(self, "_warned_no_unfreeze", False):
                self._warned_no_unfreeze = True
                logger.info(
                    "[SAVE] Model declares no UNFREEZE_AFTER_LORA; extra_trainable.safetensors will not be written. That is correct only if the pretrained load matched every key — check the load log for shape-mismatched/randomly-initialized parameters (they would be frozen at a random value and lost at inference)."
                )
            return
        param_sources = []
        try:
            param_sources.append(
                ("unwrapped", self.accelerator.unwrap_model(self.model))
            )
        except Exception:
            pass
        param_sources.append(("self.model", self.model))
        extra_sd = {}
        source_used = None
        for source_name, source_obj in param_sources:
            extra_sd = {}
            for name, param in source_obj.named_parameters():
                if any((uf in name for uf in unfreeze_names)):
                    extra_sd[name] = param.data.cpu()
            if extra_sd:
                source_used = source_name
                break
        if extra_sd:
            import safetensors.torch

            save_path = os.path.join(path, "extra_trainable.safetensors")
            safetensors.torch.save_file(extra_sd, save_path)
            logger.info(
                f"[SAVE] Saved {len(extra_sd)} extra trainable params to {save_path} (source: {source_used})"
            )
        else:
            logger.warning(
                f"[SAVE] UNFREEZE_AFTER_LORA={unfreeze_names} is set, but no matching parameters were found. extra_trainable.safetensors is not saved to {path}, so these layers cannot be restored from this checkpoint."
            )

    def _load_extra_trainable(self, path: str):
        """Load non-LoRA trainable parameters from a checkpoint."""
        extra_path = os.path.join(path, "extra_trainable.safetensors")
        if not os.path.exists(extra_path):
            return
        import safetensors.torch

        extra_sd = safetensors.torch.load_file(extra_path)
        model_sd = dict(self.model.named_parameters())
        loaded = 0
        for key, value in extra_sd.items():
            if key in model_sd:
                model_sd[key].data.copy_(value)
                loaded += 1
            else:
                logger.warning(f"Extra trainable key '{key}' not found in model")
        logger.info(
            f"[LOAD] Restored {loaded}/{len(extra_sd)} extra trainable params from {extra_path}"
        )

    def _unfreeze_model_specific_layers(self):
        """Unfreeze layers specified by the base model's UNFREEZE_AFTER_LORA.

        Some FM wrappers replace input/output projection
        layers when the channel count changes from pretrained weights.
        These randomly initialized layers must be trainable. PEFT's modules_to_save
        does not save nested modules reliably, so this sets requires_grad=True on
        the matching parameters instead.
        """
        base_model = self.model
        while hasattr(base_model, "model"):
            base_model = base_model.model
        unfreeze_names = getattr(base_model, "UNFREEZE_AFTER_LORA", [])
        if not unfreeze_names:
            return
        count = 0
        for name, param in self.model.named_parameters():
            if any((uf_name in name for uf_name in unfreeze_names)):
                if not param.requires_grad:
                    param.requires_grad = True
                    count += 1
        if count > 0:
            logger.info(
                f"Unfroze {count} parameters matching {unfreeze_names} (channel-replacement layers)"
            )

    def _get_lora_adapter_path(self) -> str | None:
        """Check if model_checkpoint is a PEFT adapter dir (not a base model dir).

        Returns the adapter dir path if it contains adapter_model.safetensors,
        None otherwise.
        """
        ckpt = self.config.model_checkpoint
        if not ckpt or not os.path.isdir(ckpt):
            return None
        adapter_file = os.path.join(ckpt, "adapter_model.safetensors")
        if os.path.exists(adapter_file):
            return ckpt
        return None

    def _setup_optimizer(self):
        """Create optimizer and learning rate scheduler."""
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.model, self.optimizer = self.accelerator.prepare(
            self.model, self.optimizer
        )
        total_steps = self._estimate_total_steps()
        warmup_steps = self.config.warmup_steps or int(
            self.config.warmup_ratio * total_steps
        )
        sched_type = self.config.lr_scheduler_type
        plateau_patience = self.config.plateau_patience
        if plateau_patience <= 0:
            min_stage_epochs = self.curriculum.get_min_stage_epochs()
            plateau_patience = max(3, min_stage_epochs // 2)
            logger.info(
                f"Auto-computed plateau_patience={plateau_patience} (half of min_stage_epochs={min_stage_epochs})"
            )
        plateau_factor = self.config.plateau_factor
        if sched_type == "plateau":
            self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=plateau_factor,
                patience=plateau_patience,
                min_lr=1e-06,
            )
        elif sched_type == "plateau_curriculum":
            self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=plateau_factor,
                patience=plateau_patience,
                min_lr=1e-06,
            )
        elif sched_type == "cosine_restarts":
            T_0 = self.config.cosine_restart_period
            if T_0 <= 0:
                n_stages = max(
                    1,
                    self.config.rollout_horizon_max - self.config.rollout_horizon_init,
                )
                end_ep = self.config.rollout_horizon_end_epoch or self.config.num_epochs
                T_0 = max(1, end_ep // n_stages)
            steps_per_epoch = max(
                1, self._estimate_total_steps() // max(1, self.config.num_epochs)
            )
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer, T_0=T_0 * steps_per_epoch, T_mult=1
            )
        elif sched_type == "cosine":
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=total_steps - warmup_steps
            )
        elif sched_type == "linear":
            self.lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=self.config.lr_end_factor,
                total_iters=total_steps,
            )
        else:
            self.lr_scheduler = torch.optim.lr_scheduler.ConstantLR(
                self.optimizer, factor=1.0
            )
        self._last_curriculum_K = None

    def _step_lr_scheduler(self, loss_value: float = None):
        """Step LR scheduler per optimizer step.

        For ReduceLROnPlateau this is a no-op — plateau is stepped once
        per epoch via ``_run_epoch_eval(avg_loss)`` instead.
        """
        if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            return
        self.lr_scheduler.step()

    def _on_curriculum_step_change(self, new_K: int):
        """Called when curriculum horizon K changes. Resets plateau_curriculum scheduler.

        For ``plateau_curriculum``, resets the internal best-metric, patience
        counter, and optionally the LR itself (when ``plateau_reset_lr=True``)
        so that the expected loss spike from a harder horizon does not
        trigger an LR reduction and the optimizer has full learning capacity
        for the new difficulty level.
        """
        if self._last_curriculum_K is not None and new_K != self._last_curriculum_K:
            if self.config.lr_scheduler_type == "plateau_curriculum":
                self.lr_scheduler.best = self.lr_scheduler.mode_worse
                self.lr_scheduler.num_bad_epochs = 0
                self.lr_scheduler.cooldown_counter = 0
                if self.config.plateau_reset_lr:
                    for pg in self.optimizer.param_groups:
                        pg["lr"] = self.config.learning_rate
                lr_now = self.optimizer.param_groups[0]["lr"]
                logger.info(
                    f"[plateau_curriculum] Horizon changed {self._last_curriculum_K}→{new_K}: reset plateau patience & best metric, lr={lr_now:.2e}"
                )
        self._last_curriculum_K = new_K

    def _nvml_handle(self, index: int):
        """NVML device handle, initialized lazily and cached; None if unavailable."""
        if not hasattr(self, "_nvml_cache"):
            try:
                import pynvml

                pynvml.nvmlInit()
                self._nvml_cache = pynvml.nvmlDeviceGetHandleByIndex(index)
            except Exception:
                self._nvml_cache = None
        return self._nvml_cache

    def _gpu_memory_note(self) -> str:
        """Compact GPU-memory record, appended to each epoch's log line."""
        if not torch.cuda.is_available():
            return ""
        try:
            device = self.accelerator.device
            index = (
                device.index
                if getattr(device, "index", None) is not None
                else torch.cuda.current_device()
            )
            peak_ep = torch.cuda.max_memory_allocated(index) / 1024**3
            self._peak_mem_gb = max(getattr(self, "_peak_mem_gb", 0.0), peak_ep)
            reserved = torch.cuda.memory_reserved(index) / 1024**3
            total = torch.cuda.get_device_properties(index).total_memory / 1024**3
            torch.cuda.reset_peak_memory_stats(index)
            note = f", mem_peak_ep={peak_ep:.2f}GB, mem_peak_run={self._peak_mem_gb:.2f}GB, mem_reserved={reserved:.2f}GB, mem_total={total:.1f}GB"
            handle = self._nvml_handle(index)
            if handle is not None:
                import pynvml

                used = pynvml.nvmlDeviceGetMemoryInfo(handle).used / 1024**3
                note += f", mem_nvml={used:.2f}GB"
            return note
        except Exception as exc:
            logger.debug(f"GPU memory probe failed: {type(exc).__name__}: {exc}")
            return ""

    def _run_epoch_eval(self, avg_epoch_loss: float, step_scheduler: bool = True):
        """Run evaluation at epoch boundary and update plateau scheduler."""
        plateau_metric = avg_epoch_loss
        if self.config.eval_strategy != "no" and self.eval_dataset is not None:
            try:
                eval_metrics = self.evaluate()
                self._log_metrics(eval_metrics)
                self._fire_callbacks("on_evaluate", metrics=eval_metrics)
                rmse_keys = sorted(
                    [k for k in eval_metrics if k.endswith("_rmse")],
                    key=lambda k: int(k.split("_")[1]),
                )
                if rmse_keys:
                    mid_key = rmse_keys[len(rmse_keys) // 2]
                    plateau_metric = eval_metrics[mid_key]
            except Exception as exc:
                logger.warning(
                    f"Evaluation failed at step {self.global_step}: {type(exc).__name__}: {exc}  — continuing training"
                )
        if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            if step_scheduler:
                self.lr_scheduler.step(plateau_metric)
            else:
                logger.info(
                    "Epoch performed no optimizer updates; holding the LR schedule (a frozen model's eval metric is not a plateau)."
                )

    def _setup_curriculum(self):
        """Initialize curriculum scheduler for rollout horizon."""
        from solver_teacher.curriculum import CurriculumScheduler

        if self.config.rollout_horizon_end_epoch is None:
            self.config.rollout_horizon_end_epoch = self.config.num_epochs
        self.curriculum = CurriculumScheduler.from_config(self.config)

    def _setup_replay_buffer(self):
        """Initialize the optional replay buffer."""
        self.replay_buffer = None
        if self.config.use_replay:
            from solver_teacher.replay import ReplayBuffer

            self.replay_buffer = ReplayBuffer(max_size=self.config.replay_buffer_size)
            logger.info(
                f"Replay buffer: size={self.config.replay_buffer_size}, ratio={self.config.replay_ratio}"
            )

    def _setup_run_directory(self):
        """Create run directories (Results + Weights) using hierarchical structure.

        The run_manager is created on ALL ranks (it's pure path computation).
        Only rank 0 creates directories and saves config files.  This ensures
        _setup_resume() can locate checkpoints on every rank, preventing the
        DDP deadlock where rank 0 resumes from epoch N while rank 1 starts
        from epoch 0.
        """
        self.run_manager = self.config.get_run_manager()
        if self.accelerator.is_main_process:
            self.run_manager.create_all()
            self.config.output_dir = self.run_manager.results_dir
            self.config.save_yaml(self.run_manager.config_path())
            weights_config_path = os.path.join(
                self.run_manager.weights_dir, "config.yaml"
            )
            self.config.save_yaml(weights_config_path)
            logger.info(f"Run ID: {self.run_manager.run_id}")
            logger.info(f"Results dir: {self.run_manager.results_dir}")
            logger.info(f"Weights dir: {self.run_manager.weights_dir}")
            logger.info(f"Train dir:   {self.run_manager.train_dir}")

    def _estimate_total_steps(self) -> int:
        """Estimate update count for the selected SaT-0/SFT phase."""
        if self.config.max_steps > 0:
            return self.config.max_steps
        count = len(self.train_dataset) if self.train_dataset is not None else 1
        drop_last = (
            self.config.sft_drop_last
            if self.config.phase == "sft"
            else self.config.sat_drop_last
        )
        batches = (
            count // self.config.batch_size
            if drop_last
            else math.ceil(count / self.config.batch_size)
        )
        return max(1, batches) * self.config.num_epochs

    def _reached_max_steps(self) -> bool:
        """Whether the configured global optimizer-step budget is exhausted."""
        return self.config.max_steps > 0 and self.global_step >= self.config.max_steps

    def get_rollout_horizon(self, iteration: int) -> int:
        """K_n from curriculum scheduler."""
        return self.curriculum.get_horizon(iteration)

    def train_sft(self):
        """Supervised fine-tuning with multi-step autoregressive unrolling.

        Uses TrajectorySliceDataset which returns (initial_state, reference_rollout).

        Key design choices:
        - Data is fed at native resolution
        - Uses the loss from loss_config, as in SaT-0 training
        - Multi-step autoregressive rollout: the model predicts rollout_horizon_max
          steps, and the loss is averaged over all steps. With
          rollout_horizon_max=1 this is single-step training.
        - Unroll curriculum: when ``rollout_horizon_init`` < ``rollout_horizon_max``,
          the dataset is built with max ``rollout_horizon_max``, and the effective
          unroll count ramps per-epoch via CurriculumScheduler. Reference
          rollout windows are truncated dynamically, keeping ``__len__``
          constant so every epoch has the same number of updates.
        """
        logger.info("=== Supervised Fine-Tuning (SFT) ===")
        dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True,
            drop_last=getattr(self.config, "sft_drop_last", False),
        )
        dataloader = self.accelerator.prepare(dataloader)
        use_composite_loss = self.loss_fn is not None
        sft_epoch_count = self.config.num_epochs
        rollout_horizon_max = self.config.rollout_horizon_max
        sft_unroll_curriculum = None
        if self.config.rollout_horizon_init < self.config.rollout_horizon_max:
            from solver_teacher.curriculum import CurriculumScheduler

            sft_end_epoch = (
                self.config.rollout_horizon_end_epoch or self.config.num_epochs
            )
            sft_unroll_curriculum = CurriculumScheduler(
                K_init=self.config.rollout_horizon_init,
                K_max=self.config.rollout_horizon_max,
                end_epoch=sft_end_epoch,
                schedule=self.config.rollout_horizon_schedule,
            )
            logger.info(
                f"SFT: {sft_epoch_count} epochs, batch_size={self.config.batch_size}, rollout_horizon={self.config.rollout_horizon_init}→{rollout_horizon_max} (schedule={self.config.rollout_horizon_schedule})"
            )
        else:
            logger.info(
                f"SFT: {sft_epoch_count} epochs, batch_size={self.config.batch_size}, rollout_horizon_max={rollout_horizon_max}"
            )
        start_epoch = self._completed_sft_epochs
        resume_batches = max(0, self._resume_step - start_epoch * len(dataloader))
        if self._resume_step > 0:
            logger.info(
                f"[RESUME] SFT: epoch {start_epoch}, skipping {resume_batches} consumed batches"
            )
        self.model.train()
        for epoch in range(start_epoch, sft_epoch_count):
            if self.should_stop or self._reached_max_steps():
                break
            if sft_unroll_curriculum is not None:
                S_eff = sft_unroll_curriculum.get_horizon(epoch)
                self._on_curriculum_step_change(S_eff)
            else:
                S_eff = rollout_horizon_max
            self.current_epoch = epoch
            self._fire_callbacks("on_epoch_begin", epoch=epoch)
            epoch_loss = 0.0
            num_batches = 0
            batches_seen = 0
            for batch_index, batch in enumerate(dataloader):
                if self.should_stop or self._reached_max_steps():
                    break
                batches_seen = batch_index + 1
                if epoch == start_epoch and batch_index < resume_batches:
                    continue
                initial_state, ref_rollout = batch
                ref_rollout = ref_rollout[:, :S_eff]
                with self.accelerator.accumulate(self.model):
                    total_loss = torch.tensor(0.0, device=initial_state.device)
                    u = initial_state
                    for s in range(S_eff):
                        pred = self.model(u)
                        target = ref_rollout[:, s]
                        if use_composite_loss:
                            step_loss_dict = self.loss_fn(pred=pred, target=target)
                            total_loss = total_loss + step_loss_dict["total"] / S_eff
                        else:
                            total_loss = total_loss + F.mse_loss(pred, target) / S_eff
                        u = pred.detach() if self.config.sft_detach_rollout else pred
                    loss = total_loss
                    if not torch.isfinite(loss):
                        logger.warning(
                            f"SFT loss is NaN/Inf at step {self.global_step} (unroll={S_eff}). Skipping this batch's update."
                        )
                        self.optimizer.zero_grad()
                    else:
                        self.accelerator.backward(loss)
                        if self.config.max_grad_norm > 0:
                            self.accelerator.clip_grad_norm_(
                                self.model.parameters(), self.config.max_grad_norm
                            )
                        grad_ok = all(
                            (
                                torch.isfinite(p.grad).all()
                                for p in self.model.parameters()
                                if p.grad is not None
                            )
                        )
                        if grad_ok:
                            self.optimizer.step()
                        else:
                            logger.warning(
                                f"NaN/Inf in gradients at step {self.global_step}. Skipping optimizer step."
                            )
                        self._step_lr_scheduler(loss.item())
                        self.optimizer.zero_grad()
                epoch_loss += loss.item()
                num_batches += 1
                self.global_step += 1
                if self.global_step % self.config.logging_steps == 0:
                    log_dict = {
                        "sft/loss": loss.item(),
                        "sft/lr": self.optimizer.param_groups[0]["lr"],
                        "sft/epoch": epoch,
                        "sft/step": self.global_step,
                        "sft/unroll_steps": S_eff,
                        "sft/rollout_horizon": S_eff,
                    }
                    if use_composite_loss:
                        for k, v in step_loss_dict.items():
                            if k != "total":
                                log_dict[f"sft/{k}"] = (
                                    v.item() if isinstance(v, torch.Tensor) else v
                                )
                    self._log_metrics(log_dict)
                if (
                    self.config.eval_strategy == "steps"
                    and self.global_step % self.config.eval_steps == 0
                ):
                    eval_metrics = self.evaluate()
                    self._log_metrics(eval_metrics)
                    self._fire_callbacks("on_evaluate", metrics=eval_metrics)
            avg_loss = epoch_loss / max(num_batches, 1)
            self._completed_sft_epochs = epoch + int(batches_seen == len(dataloader))
            self._run_epoch_eval(avg_loss)
            logger.info(
                f"SFT Epoch {epoch}: avg_loss={avg_loss:.6f} (unroll={S_eff}){self._gpu_memory_note()}"
            )
            self._fire_callbacks(
                "on_epoch_end", epoch=epoch, metrics={"sft/loss": avg_loss}
            )

    def train_on_policy(self):
        """On-policy post-training against solver targets (SaT-0)."""
        assert self.solver is not None, (
            "A numerical teacher is required for the SaT phase"
        )
        assert self.loss_fn is not None, "Loss function is required for on-policy phase"
        try:
            self._empty_cache_every = int(os.environ.get("ST_EMPTY_CACHE_EVERY", "0"))
        except ValueError:
            self._empty_cache_every = 0
        if self._empty_cache_every > 0 and torch.cuda.is_available():
            logger.info(
                f"torch.cuda.empty_cache() every {self._empty_cache_every} step(s) (ST_EMPTY_CACHE_EVERY)"
            )
        prefix = self.config.on_policy_phase
        method = self.config.method_label
        logger.info(f"=== Solver-as-Teacher ({method}) ===")
        if self.config.num_workers > 0:
            import gc

            gc.collect()
        ic_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True,
            drop_last=self.config.sat_drop_last,
        )
        ic_dataloader = self.accelerator.prepare(ic_dataloader)
        steps_per_epoch = len(ic_dataloader)
        solver_dt = self._get_solver_dt()
        logger.info(
            f"Solver macro dt = {solver_dt}. Ensure this matches the temporal stride of the pretrained model's training data."
        )
        if hasattr(self.solver, "solver_info"):
            logger.info(f"Solver config: {self.solver.solver_info()}")
        m_max = self.config.multistep_lookahead
        decay = self.config.multistep_decay
        traj_decay = self.config.trajectory_decay
        strategy = self.config.multistep_strategy
        rollout_mode = "BPTT" if not self.config.detach_rollout else "DAgger/detach"
        logger.info(
            f"Multi-step config: m_max={m_max}, lambda={decay}, gamma={traj_decay}, strategy={strategy}, rollout_mode={rollout_mode}"
        )
        if getattr(self.solver, "projects_model_inputs", False):
            logger.info(
                "Solver model-input projection enabled: model-derived SaT branch entries (k>0) are projected before teacher queries"
            )
        on_policy_epochs = self.config.num_epochs
        logger.info(
            f"On-policy training: {on_policy_epochs} epochs × {steps_per_epoch} batches/epoch, K: {self.config.rollout_horizon_init} → {self.config.rollout_horizon_max} (end_epoch={self.config.rollout_horizon_end_epoch}, schedule={self.config.rollout_horizon_schedule})"
        )
        try:
            self._solver_sanity_check()
        except Exception as exc:
            logger.error(
                f"Solver sanity check FAILED: {type(exc).__name__}: {exc}\nCheck the numerical teacher runtime and dataset physics contract."
            )
            _flush_all_loggers()
            raise
        start_epoch = self._completed_on_policy_epochs
        resume_batches = max(0, self._resume_step - start_epoch * len(ic_dataloader))
        if self._resume_step > 0:
            logger.info(
                f"[RESUME] On-policy: epoch {start_epoch}, skipping {resume_batches} consumed batches"
            )
        for epoch in range(start_epoch, on_policy_epochs):
            if self.should_stop or self._reached_max_steps():
                break
            K = self.get_rollout_horizon(epoch)
            self._on_curriculum_step_change(K)
            self.current_epoch = epoch
            self._fire_callbacks("on_epoch_begin", epoch=epoch)
            epoch_loss = 0.0
            num_batches = 0
            batches_seen = 0
            for batch_index, batch in enumerate(ic_dataloader):
                if self.should_stop or self._reached_max_steps():
                    break
                batches_seen = batch_index + 1
                if epoch == start_epoch and batch_index < resume_batches:
                    continue
                if isinstance(batch, (tuple, list)):
                    ic_batch = batch[0].to(self.accelerator.device)
                else:
                    ic_batch = batch.to(self.accelerator.device)
                try:
                    if self.config.detach_rollout:
                        loss_dict, total_loss = self._step_dagger_incremental(
                            ic_batch, K, prefix
                        )
                    else:
                        states = self._generate_rollout_states(ic_batch, K)
                        solver_targets = self._compute_multistep_targets(states, K)
                        solver_targets, n_teacher_kept, _ = (
                            self._reject_nonfinite_teacher_targets(
                                solver_targets,
                                states,
                                K,
                                epoch=epoch,
                                batch_idx=num_batches,
                            )
                        )
                        if self.replay_buffer is not None:
                            self._add_to_replay_buffer(states, solver_targets, K)
                        with self.accelerator.accumulate(self.model):
                            loss_dict = self._compute_multistep_loss(
                                states, solver_targets, K
                            )
                            total_loss = loss_dict["total"]
                            if (
                                self.replay_buffer is not None
                                and self.replay_buffer.size > 0
                                and (self.config.replay_ratio > 0)
                            ):
                                replay_loss_dict = self._compute_replay_loss()
                                if replay_loss_dict is not None:
                                    replay_total = replay_loss_dict["total"]
                                    if torch.isfinite(replay_total):
                                        ratio = self.config.replay_ratio
                                        total_loss = (
                                            1 - ratio
                                        ) * total_loss + ratio * replay_total
                                        loss_dict["replay_total"] = replay_total
                                    else:
                                        logger.warning(
                                            f"Replay loss is {replay_total.item():.4f} (NaN/Inf) at step {self.global_step} — skipping replay blend."
                                        )
                            if n_teacher_kept == 0 or not torch.isfinite(total_loss):
                                reason = (
                                    "every teacher target was rejected as non-finite"
                                    if n_teacher_kept == 0
                                    else "loss is NaN/Inf"
                                )
                                logger.warning(
                                    f"{method} {reason} at step {self.global_step} (K={K}). Skipping this batch's update."
                                )
                                self.optimizer.zero_grad()
                            else:
                                self.accelerator.backward(total_loss)
                                if self.config.max_grad_norm > 0:
                                    self.accelerator.clip_grad_norm_(
                                        self.model.parameters(),
                                        self.config.max_grad_norm,
                                    )
                                grad_ok = all(
                                    (
                                        torch.isfinite(p.grad).all()
                                        for p in self.model.parameters()
                                        if p.grad is not None
                                    )
                                )
                                if grad_ok:
                                    self.optimizer.step()
                                else:
                                    logger.warning(
                                        f"NaN/Inf in gradients at step {self.global_step}. Skipping optimizer step."
                                    )
                                self._step_lr_scheduler(
                                    total_loss.item()
                                    if isinstance(total_loss, torch.Tensor)
                                    else total_loss
                                )
                                self.optimizer.zero_grad()
                except Exception as exc:
                    logger.error(
                        f"CRASH in on-policy rollout/teacher at epoch {epoch}, batch {num_batches}, K={K}, global_step={self.global_step}: {type(exc).__name__}: {exc}"
                    )
                    logger.error(traceback.format_exc())
                    _flush_all_loggers()
                    raise
                epoch_loss += (
                    total_loss.item()
                    if isinstance(total_loss, torch.Tensor)
                    else total_loss
                )
                num_batches += 1
                self.global_step += 1
                if (
                    self._empty_cache_every
                    and self.global_step % self._empty_cache_every == 0
                ):
                    torch.cuda.empty_cache()
                if self.global_step % self.config.logging_steps == 0:
                    log_dict = {}
                    for k, v in loss_dict.items():
                        val = v.item() if isinstance(v, torch.Tensor) else v
                        log_dict[f"{prefix}/{k}"] = val
                    log_dict[f"{prefix}/total"] = (
                        total_loss.item()
                        if isinstance(total_loss, torch.Tensor)
                        else total_loss
                    )
                    log_dict.update(
                        {
                            f"{prefix}/horizon": K,
                            f"{prefix}/epoch": epoch,
                            f"{prefix}/batch": num_batches,
                            f"{prefix}/lr": self.optimizer.param_groups[0]["lr"],
                        }
                    )
                    self._log_metrics(log_dict)
                if (
                    self.config.eval_strategy == "steps"
                    and self.global_step % self.config.eval_steps == 0
                ):
                    eval_metrics = self.evaluate()
                    self._log_metrics(eval_metrics)
                    self._fire_callbacks("on_evaluate", metrics=eval_metrics)
            avg_loss = epoch_loss / max(num_batches, 1)
            self._completed_on_policy_epochs = epoch + int(
                batches_seen == len(ic_dataloader)
            )
            self._run_epoch_eval(avg_loss)
            logger.info(
                f"{method} Epoch {epoch}/{on_policy_epochs}: K={K}, avg_loss={avg_loss:.6f}, batches={num_batches}{self._gpu_memory_note()}"
            )
            _flush_all_loggers()
            self._fire_callbacks(
                "on_epoch_end",
                epoch=epoch,
                metrics={f"{prefix}/avg_loss": avg_loss, f"{prefix}/horizon": K},
            )

    def _solver_sanity_check(self):
        """Run a single solver step on a dummy input to verify the solver works.

        Catches JAX memory allocation failures, CUDA errors, IPC issues,
        and other platform problems BEFORE the training loop starts.
        Otherwise such a failure would end the run without a log entry.

        Uses a small-amplitude smooth field to avoid extreme spatial
        gradients in the teacher's initial state.
        """
        if self.solver is None:
            return
        logger.info("Running solver sanity check...")
        mc = self.config.model_config
        n_spatial = getattr(self.config, "num_spatial_dims", 2)
        in_ch, spatial_shape = (None, None)
        try:
            if self.train_dataset is not None and len(self.train_dataset) > 0:
                sample = self.train_dataset[0]
                ic = sample[0] if isinstance(sample, (tuple, list)) else sample
                if hasattr(ic, "shape") and len(ic.shape) >= n_spatial + 1:
                    in_ch = int(ic.shape[0])
                    spatial_shape = tuple((int(s) for s in ic.shape[1:]))
                    logger.debug(
                        f"Sanity-check shape from dataset: in_ch={in_ch}, spatial_shape={spatial_shape}"
                    )
        except Exception as exc:
            logger.debug(f"Could not read dataset shape for sanity check: {exc}")
        if in_ch is None:
            in_ch = mc.get("in_channels") or mc.get("num_channels") or 2
        if spatial_shape is None:
            spatial = mc.get("sample_size") or 160
            spatial_shape = (int(spatial),) * n_spatial
        dummy_shape = (in_ch,) + spatial_shape
        dummy = torch.randn(*dummy_shape, device="cpu") * 0.01
        try:
            result = self.solver.step(dummy, dt=self._get_solver_dt())
            if result.shape != dummy.shape or not torch.isfinite(result).all():
                raise RuntimeError("Numerical teacher returned an invalid state")
            has_nan = False
            logger.info(
                f"Solver sanity check PASSED: input shape={dummy.shape}, output shape={result.shape}, has_nan={has_nan}"
            )
        except Exception as exc:
            logger.error(f"Solver sanity check FAILED: {exc}")
            raise

    def _generate_rollout_states(self, u0: torch.Tensor, K: int) -> List[torch.Tensor]:
        """Generate on-policy rollout — dual-mode (BPTT or DAgger/detach).

        Returns a list of K+1 tensors: [u0, state_1, ..., state_K].

        Mode A (BPTT, detach_rollout=False):
            model.train(); sequential model(u) with gradient retained.
            states form one connected computation graph.
            Gradient depth at states[k]: k Jacobians.

        Mode B (DAgger/detach, detach_rollout=True):
            Phase 1a: model.eval() + no_grad → detached rollout states.
            Phase 1b: model.train() → re-forward each detached state with
                      gradient (depth-1).
            states[k+1] has gradient through exactly one model composition.

        Args:
            u0: Initial conditions [B, C, *spatial].
            K: Rollout horizon (number of steps).

        Returns:
            List of K+1 tensors [u0, s1, ..., sK].
        """
        if not self.config.detach_rollout:
            self.model.train()
            states = [u0]
            u = u0
            for k in range(K):
                u = self.model(u)
                states.append(u)
            return states
        else:
            self.model.eval()
            detached_states = [u0]
            u = u0
            with torch.no_grad():
                for k in range(K):
                    u = self.model(u).detach()
                    detached_states.append(u)
            self.model.train()
            states = [detached_states[0]]
            for k in range(K):
                p = self.model(detached_states[k].detach())
                states.append(p)
            return states

    def _setup_solver_pool(self):
        """Initialize SolverPool for parallel branch computation (LPT backend)."""
        self.solver_pool = None
        if (
            self.solver is not None
            and self.config.solver_workers > 1
            and (self.config.solver_backend == "lpt")
        ):
            try:
                from solver_teacher.solvers.pool import SolverPool
                from solver_teacher.solvers.exponax_wrapper import ExponaxSolver

                if isinstance(self.solver, ExponaxSolver):
                    self.solver_pool = SolverPool(
                        solver_factory=lambda: ExponaxSolver.from_config(self.config),
                        num_workers=self.config.solver_workers,
                    )
                    logger.info(
                        f"SolverPool enabled: {self.config.solver_workers} workers, backend={self.config.solver_backend}"
                    )
                else:
                    logger.info(
                        f"LPT backend requested but solver is {type(self.solver).__name__} (not ExponaxSolver). Falling back to solver_vectorization."
                    )
            except Exception as exc:
                logger.warning(
                    f"Failed to create SolverPool: {exc}. Falling back to solver_vectorization."
                )

    def _setup_resume(self):
        """Resume from the latest checkpoint if ``config.resume`` is True.

        When ``resume=True``, auto-discovers the most recent
        ``checkpoint-*`` directory inside the run's weights directory
        and loads full training state (model + optimizer + scheduler +
        step + per-phase epoch counters).

        Runs on ALL ranks so that every process loads the same
        checkpoint state.  This prevents DDP deadlocks where rank 0
        skips to epoch N while rank 1 starts from epoch 0.

        Must be called AFTER optimizer, scheduler, and run_directory setup.
        """
        if not self.config.resume:
            return
        self.accelerator.wait_for_everyone()
        import glob as _glob

        pattern = os.path.join(self.run_manager.weights_dir, "checkpoint-*")
        ckpts = sorted(
            _glob.glob(pattern), key=lambda p: int(os.path.basename(p).split("-")[-1])
        )
        if not ckpts:
            logger.warning(
                f"[LOAD] resume=True but no checkpoint-* dirs found in {self.run_manager.weights_dir}. Starting fresh."
            )
            return
        resume_path = ckpts[-1]
        logger.info(f"[LOAD] Resolved latest checkpoint → {resume_path}")
        if not os.path.isdir(resume_path):
            logger.warning(
                f"[LOAD] {resume_path!r} is not a directory. Skipping resume."
            )
            return
        self.load_checkpoint(resume_path)

    def _compute_multistep_targets(
        self, states: List[torch.Tensor], K: int
    ) -> Dict[int, List[torch.Tensor]]:
        """Branch solver multi-step from each rollout state.

        For each branching point k = 0..K-1, rolls the solver forward
        m_k steps, where m_k depends on config.multistep_strategy:
          - "truncate": m_k = min(m_max, K - k)
          - "fixed":    m_k = m_max (skip if K - k < m_max)

        Dispatch by solver_backend (all use vmap vectorization):
          - "state_vectorization":  all active branches batched at each depth
          - "solver_vectorization": one fused chain per branch (vmap + lax.scan)
          - "lpt": solver vectorization spread over a SolverPool (not in the paper)

        All solver targets are detached (no gradient through solver).

        Args:
            states: List of K+1 tensors from _generate_rollout_states.
            K: Rollout horizon.

        Returns:
            Dict mapping k -> [S^1(û_k), S^2(û_k), ..., S^{m_k}(û_k)].
            Each S^j is a detached [B, C, *spatial] tensor.
        """
        import time

        t0 = time.perf_counter()
        backend = self.config.solver_backend
        if backend == "lpt" and self.solver_pool is not None:
            result = self.solver_pool.compute_all_branches(
                states,
                K,
                self.config.multistep_lookahead,
                self.config.multistep_strategy,
                dt=self._get_solver_dt(),
            )
            elapsed = time.perf_counter() - t0
            logger.debug(
                f"Solver branching (lpt, {self.config.solver_workers} workers): {elapsed:.3f}s"
            )
            return result
        if backend in ("solver_vectorization", "lpt"):
            result = self._compute_multistep_targets_solver_vectorized(states, K)
            elapsed = time.perf_counter() - t0
            logger.debug(f"Solver branching (solver_vectorization): {elapsed:.3f}s")
            return result
        result = self._compute_multistep_targets_state_vectorized(states, K)
        elapsed = time.perf_counter() - t0
        logger.debug(f"Solver branching (state_vectorization): {elapsed:.3f}s")
        return result

    def _prepare_solver_branch_input(
        self, state: torch.Tensor, branch_k: int
    ) -> torch.Tensor:
        """Detach one student state; project it first if the solver asks for that."""
        branch_state = state.detach()
        if branch_k <= 0 or not getattr(self.solver, "projects_model_inputs", False):
            return branch_state
        projected = self.solver.project_model_input_batch(branch_state)
        if projected.shape != branch_state.shape:
            raise ValueError(
                f"solver model-input projection changed branch shape from {tuple(branch_state.shape)} to {tuple(projected.shape)}"
            )
        if not torch.isfinite(projected).all():
            raise ValueError(
                f"solver model-input projection produced NaN/Inf at branch k={branch_k}"
            )
        return projected.detach()

    def _compute_multistep_targets_solver_vectorized(
        self, states: List[torch.Tensor], K: int
    ) -> Dict[int, List[torch.Tensor]]:
        """Solver vectorization: per-branch chain with vmap + lax.scan.

        For each branch k, computes the entire solver chain
        [S¹(û_k), ..., S^{m_k}(û_k)] in a single fused XLA dispatch
        via multi_step_chain_batch() (vmap + lax.scan internally).

        Bridge round-trips: K (one per branch).
        """
        m_max = self.config.multistep_lookahead
        strategy = self.config.multistep_strategy
        dt = self._get_solver_dt()
        solver_targets: Dict[int, List[torch.Tensor]] = {k: [] for k in range(K)}

        def get_mk(k: int) -> int:
            if strategy == "truncate":
                return min(m_max, K - k)
            return m_max if K - k >= m_max else 0

        for k in range(K):
            m_k = get_mk(k)
            if m_k > 0:
                solver_targets[k] = self.solver.multi_step_chain_batch(
                    self._prepare_solver_branch_input(states[k], k), m_k, dt=dt
                )
        return solver_targets

    def _compute_multistep_targets_state_vectorized(
        self, states: List[torch.Tensor], K: int
    ) -> Dict[int, List[torch.Tensor]]:
        """State vectorization: depth-by-depth solver branching with vmap.

        Iterates over depth level j. At each depth, all active branches
        are concatenated into a mega-batch and processed in a single
        vmap dispatch via solver.step_batch().

        Bridge round-trips: m_max (one per depth level).
        """
        m_max = self.config.multistep_lookahead
        strategy = self.config.multistep_strategy
        dt = self._get_solver_dt()
        solver_targets: Dict[int, List[torch.Tensor]] = {k: [] for k in range(K)}

        def get_mk(k: int) -> int:
            if strategy == "truncate":
                return min(m_max, K - k)
            return m_max if K - k >= m_max else 0

        active_solver_state: Dict[int, torch.Tensor] = {}
        for k in range(K):
            if get_mk(k) > 0:
                active_solver_state[k] = self._prepare_solver_branch_input(states[k], k)
        for j in range(m_max):
            active = {
                k: s
                for k, s in active_solver_state.items()
                if len(solver_targets[k]) < get_mk(k)
            }
            if not active:
                break
            sorted_keys = sorted(active.keys())
            B = active[sorted_keys[0]].shape[0]
            batch = torch.cat([active[k] for k in sorted_keys], dim=0)
            if hasattr(self.solver, "step_batch") and self.solver.supports_batch:
                batch_next = self.solver.step_batch(batch, dt)
            else:
                results = []
                for sample_idx in range(batch.shape[0]):
                    try:
                        result = self.solver.step(batch[sample_idx], dt)
                    except Exception as exc:
                        branch_idx = sample_idx // B
                        k = sorted_keys[branch_idx]
                        logger.error(
                            f"Solver.step() FAILED at branch k={k}, depth j={j}, sample {sample_idx % B}: {type(exc).__name__}: {exc}. Input range: [{batch[sample_idx].min():.4f}, {batch[sample_idx].max():.4f}], Input norm: {batch[sample_idx].norm():.4f}"
                        )
                        _flush_all_loggers()
                        raise
                    results.append(result)
                batch_next = torch.stack(results)
            chunks = batch_next.split(B, dim=0)
            for i, k in enumerate(sorted_keys):
                solver_targets[k].append(chunks[i].detach())
                active_solver_state[k] = chunks[i].detach()
        return solver_targets

    def _reject_nonfinite_teacher_targets(
        self,
        solver_targets: Dict[int, List[torch.Tensor]],
        states: List[torch.Tensor],
        K: int,
        epoch: Optional[int] = None,
        batch_idx: Optional[int] = None,
    ) -> Tuple[Dict[int, List[torch.Tensor]], int, int]:
        """Drop teacher targets that are not finite, instead of training on them.

        The solver can return NaN or Inf when the student has drifted to a state it
        cannot integrate.

        - Each branch is cut at its first non-finite depth. Deeper targets are computed
          from that one, so they cannot be used either.
        - A branch without any finite target is dropped. The loss is normalized by the
          weights of the remaining targets.
        - A target is rejected if any sample of the batch is non-finite.

        Args:
            solver_targets: Dict from :meth:`_compute_multistep_targets`.
            states: Rollout states, used only for the diagnostic log line.
            K: Rollout horizon.
            epoch: Epoch index, for logging.
            batch_idx: Batch index within the epoch, for logging.

        Returns:
            ``(targets, n_kept, n_dropped)``, where the counts are over individual
            ``(k, j)`` targets.
        """
        as_list = not hasattr(solver_targets, "get")

        def _branch(k: int) -> List[torch.Tensor]:
            try:
                return solver_targets[k]
            except (KeyError, IndexError):
                return []

        sanitised_rows: List[List[torch.Tensor]] = []
        n_kept = 0
        n_dropped = 0
        where = ""
        if epoch is not None:
            where = f" at epoch {epoch}, batch {batch_idx}"
        for k in range(K):
            targets = _branch(k)
            good: List[torch.Tensor] = []
            for j, tgt in enumerate(targets):
                if torch.isfinite(tgt).all():
                    good.append(tgt)
                    continue
                n_dropped += len(targets) - j
                src = states[k] if k < len(states) else None
                src_range = (
                    f"[{src.min():.2f}, {src.max():.2f}]" if src is not None else "n/a"
                )
                logger.warning(
                    f"REJECTED non-finite teacher signal{where}: branch k={k}, depth j={j}/{len(targets)} (dropping depths j>={j}). Solver input range: {src_range}. The student reached a state the solver cannot integrate; this branch contributes no loss for this batch."
                )
                break
            sanitised_rows.append(good)
            n_kept += len(good)
        if n_dropped:
            self._teacher_rejections = (
                getattr(self, "_teacher_rejections", 0) + n_dropped
            )
        sanitised = (
            sanitised_rows
            if as_list
            else {k: row for k, row in enumerate(sanitised_rows)}
        )
        return (sanitised, n_kept, n_dropped)

    def _compute_multistep_loss(
        self,
        states: List[torch.Tensor],
        solver_targets: Dict[int, List[torch.Tensor]],
        K: int,
    ) -> Dict[str, torch.Tensor]:
        """Dynamics loss: a weighted mean of per-step losses (the SaT-0 objective).

        For every rollout position k and branch depth j = 1, ..., m_k:
            prediction = student state k + j
            target     = solver result j steps after student state k
            weight     = trajectory_decay**k * multistep_decay**(j - 1)
        loss = sum(weight * step_loss(prediction, target)) / sum(weight)

        The decays are gamma and lambda in the paper. The code counts depth from 0,
        so solver_targets[k][j] is the solver result j + 1 steps after state k.

        states[k+j+1] carries gradient:
          - Mode A (BPTT): chain grad, depth k+j+1
          - Mode B (DAgger/detach): single-step grad, depth 1
        solver_targets[k][j] is always detached.

        When multistep_lookahead=1 and both decays are 1.0, this reduces
        exactly to one-step on-policy solver correction.

        Args:
            states: List of K+1 tensors from _generate_rollout_states.
            solver_targets: Dict from _compute_multistep_targets.
            K: Rollout horizon.

        Returns:
            Dict with per-component losses and "total".
        """
        device = self.accelerator.device
        decay = self.config.multistep_decay
        traj_decay = self.config.trajectory_decay
        all_losses = defaultdict(lambda: torch.tensor(0.0, device=device))
        W = 0.0
        pred_list = []
        target_list = []
        for k in range(K):
            for j, target in enumerate(solver_targets[k]):
                state_idx = k + j + 1
                if state_idx > K:
                    break
                w_j = traj_decay**k * decay**j
                model_output = states[state_idx].to(device)
                solver_target = target.to(device)
                step_losses = self.loss_fn(
                    pred=model_output,
                    target=solver_target,
                    u_curr=states[k].detach().to(device),
                    u_next=model_output,
                    dt=self._get_solver_dt(),
                )
                for name, val in step_losses.items():
                    all_losses[name] = all_losses[name] + w_j * val
                W += w_j
            if len(solver_targets[k]) > 0:
                pred_list.append(states[k + 1].to(device))
                target_list.append(solver_targets[k][0].to(device))
        if W > 0:
            for name in all_losses:
                all_losses[name] = all_losses[name] / W
        else:
            _ = all_losses["total"]
        return dict(all_losses)

    def _step_dagger_incremental(
        self,
        ic_batch: torch.Tensor,
        K: int,
        prefix: str,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """DAgger/detach step with incremental backward — O(1) peak activation memory.

        Merges Phase 1a (rollout), Phase 1b (re-forward), loss, and backward
        into a single loop.  Only ONE backward graph is alive at any time,
        reducing PyTorch reserved memory from O(K) to O(1).

        The loss is the same as in ``_compute_multistep_loss``, only summed in another
        order: all terms that use the same student output are handled together, so each
        output needs one backward call. Output ``idx`` appears in every term with
        k + j + 1 == idx, where k is the rollout position and j the depth counted from 0.

        Gradients accumulate across K backward calls exactly as if we had
        computed the full loss and called backward once.

        Args:
            ic_batch: Initial conditions [B, C, *spatial].
            K: Rollout horizon.
            prefix: Logging prefix (e.g. "sat").

        Returns:
            Tuple of (loss_dict, total_loss_value) where total_loss_value
            is a float-like (for logging; backward already called).
        """
        device = self.accelerator.device
        decay = self.config.multistep_decay
        traj_decay = self.config.trajectory_decay
        self.model.eval()
        detached_states = [ic_batch]
        u = ic_batch
        with torch.no_grad():
            for k in range(K):
                u = self.model(u).detach()
                detached_states.append(u)
        solver_targets = self._compute_multistep_targets(detached_states, K)
        solver_targets, _n_teacher_kept, _ = self._reject_nonfinite_teacher_targets(
            solver_targets, detached_states, K
        )
        if self.replay_buffer is not None:
            self._add_to_replay_buffer(detached_states, solver_targets, K)
        W = 0.0
        for k in range(K):
            for j in range(len(solver_targets[k])):
                if k + j + 1 <= K:
                    W += traj_decay**k * decay**j
        if W == 0.0:
            W = 1.0
        terms_by_idx: Dict[int, List[Tuple[int, int, torch.Tensor]]] = defaultdict(list)
        for k in range(K):
            for j, target in enumerate(solver_targets[k]):
                state_idx = k + j + 1
                if state_idx > K:
                    break
                terms_by_idx[state_idx].append((k, j, target))
        self.model.train()
        self.optimizer.zero_grad()
        all_losses: Dict[str, float] = defaultdict(float)
        total_loss_val = 0.0
        pred_detached_list = []
        target_1step_list = []
        with self.accelerator.accumulate(self.model):
            for idx in range(1, K + 1):
                p = self.model(detached_states[idx - 1].detach())
                pred_detached_list.append(p.detach())
                if len(solver_targets[idx - 1]) > 0:
                    target_1step_list.append(solver_targets[idx - 1][0].to(device))
                terms = terms_by_idx.get(idx, [])
                if not terms:
                    continue
                partial_loss = torch.tensor(0.0, device=device)
                for k, j, target in terms:
                    w_j = traj_decay**k * decay**j
                    solver_target = target.to(device)
                    step_losses = self.loss_fn(
                        pred=p,
                        target=solver_target,
                        u_curr=detached_states[k].detach().to(device),
                        u_next=p,
                        dt=self._get_solver_dt(),
                    )
                    for name, val in step_losses.items():
                        all_losses[name] += w_j * val.item() / W
                    partial_loss = partial_loss + w_j * step_losses["total"]
                scaled_loss = partial_loss / W
                self.accelerator.backward(scaled_loss)
                total_loss_val += scaled_loss.item()
            if (
                self.replay_buffer is not None
                and self.replay_buffer.size > 0
                and (self.config.replay_ratio > 0)
            ):
                replay_loss_dict = self._compute_replay_loss()
                if replay_loss_dict is not None:
                    replay_total = replay_loss_dict["total"]
                    if torch.isfinite(replay_total):
                        ratio = self.config.replay_ratio
                        scaled_replay = ratio * replay_total
                        self.accelerator.backward(scaled_replay)
                        total_loss_val = (
                            1 - ratio
                        ) * total_loss_val + ratio * replay_total.item()
                        all_losses["replay_total"] = replay_total.item()
            grad_ok = all(
                (
                    torch.isfinite(p.grad).all()
                    for p in self.model.parameters()
                    if p.grad is not None
                )
            )
            if grad_ok and total_loss_val != 0.0:
                if self.config.max_grad_norm > 0:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.config.max_grad_norm
                    )
                self.optimizer.step()
            elif not grad_ok:
                logger.warning(
                    f"NaN/Inf in gradients at step {self.global_step}. Skipping optimizer step."
                )
            self._step_lr_scheduler(total_loss_val)
            self.optimizer.zero_grad()
        loss_dict = {
            name: torch.tensor(val, device=device) for name, val in all_losses.items()
        }
        loss_dict["total"] = torch.tensor(total_loss_val, device=device)
        return (loss_dict, loss_dict["total"])

    def _get_ic_dataloader(self) -> DataLoader:
        """Get or create the IC dataloader (lazy, cached)."""
        if not hasattr(self, "_ic_dataloader"):
            self._ic_dataloader = DataLoader(
                self.train_dataset,
                batch_size=self.config.batch_size,
                shuffle=True,
                num_workers=self.config.num_workers,
                pin_memory=True,
                drop_last=self.config.sat_drop_last,
            )
            self._ic_iter = iter(self._ic_dataloader)
        return self._ic_dataloader

    def _sample_initial_conditions(self) -> torch.Tensor:
        """Sample a batch of initial conditions from the dataset.

        Returns: [B, C, *spatial] tensor on accelerator device.
        """
        if self.train_dataset is None:
            raise ValueError("train_dataset is required for SaT")
        self._get_ic_dataloader()
        try:
            batch = next(self._ic_iter)
        except StopIteration:
            self._ic_iter = iter(self._ic_dataloader)
            batch = next(self._ic_iter)
        if isinstance(batch, (tuple, list)):
            return batch[0].to(self.accelerator.device)
        return batch.to(self.accelerator.device)

    def _get_solver_dt(self) -> float:
        """Return the solver's macro time step."""
        if self.solver is not None and hasattr(self.solver, "macro_dt"):
            return self.solver.macro_dt
        from solver_teacher.solvers.timing import macro_dt_from_solver_config

        return macro_dt_from_solver_config(self.config.solver_config)

    def _add_to_replay_buffer(
        self,
        states: List[torch.Tensor],
        solver_targets: Dict[int, List[torch.Tensor]],
        K: int,
    ) -> None:
        """Store (state, 1-step solver target) pairs in the replay buffer.

        Uses only the first solver target (j=0) per branching point,
        maintaining compatibility with the replay loss which operates
        on single-step (state, target) pairs.
        """
        if self.replay_buffer is None:
            return
        for k in range(K):
            if len(solver_targets[k]) > 0:
                self.replay_buffer.add(states[k].detach(), solver_targets[k][0])

    def _compute_replay_loss(self) -> Optional[Dict[str, torch.Tensor]]:
        """Sample a batch from the replay buffer and compute per-step loss.

        Returns:
            Dict with per-step loss values, or None if buffer is empty.
        """
        if self.replay_buffer is None or self.replay_buffer.size == 0:
            return None
        device = self.accelerator.device
        states, targets = self.replay_buffer.sample(self.config.batch_size)
        states = states.to(device)
        targets = targets.to(device)
        pred = self.model(states)
        return self.loss_fn(pred=pred, target=targets)

    def train(self):
        """Run the full training pipeline based on config.phase.

        Wraps each phase in a try/except to ensure crashes (including
        JAX OOM, CUDA errors, etc.) are logged and flushed before the
        process dies.
        """
        self._fire_callbacks("on_train_begin")
        try:
            if self.config.phase == "sft":
                self.train_sft()
            if self.config.phase in ("sat",):
                self.train_on_policy()
        except Exception as exc:
            logger.error(
                f"FATAL: Training crashed at global_step={self.global_step}, phase={self.config.phase}: {type(exc).__name__}: {exc}"
            )
            logger.error(traceback.format_exc())
            _flush_all_loggers()
            raise
        self._fire_callbacks("on_train_end")

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluate model on long rollouts at multiple horizons.

        Returns:
            Dict of metric_name → value, e.g.:
            {"eval_10_rmse": 0.023, "eval_50_rmse": 0.089, ...}
        """
        if self.eval_dataset is None:
            logger.warning("No eval_dataset provided. Skipping evaluation.")
            return {}
        from solver_teacher.evaluation import EvaluationEngine

        engine = EvaluationEngine.from_config(self.config)
        unwrapped = self.accelerator.unwrap_model(self.model)
        if isinstance(self.eval_dataset, torch.Tensor):
            eval_data = self.eval_dataset
        elif hasattr(self.eval_dataset, "data"):
            eval_data = self.eval_dataset.data
        else:
            logger.warning(
                "Cannot extract tensor from eval_dataset. Skipping evaluation."
            )
            return {}
        all_metrics = engine.evaluate(
            model=unwrapped, eval_data=eval_data, device=self.accelerator.device
        )
        logger.info(f"Evaluation: {all_metrics}")
        return all_metrics

    def save_model(self, path: Optional[str] = None):
        """Save model weights only (PEFT-aware).

        This is a lightweight save -- model state_dict + config.yaml.
        For full checkpoint with optimizer/scheduler state, use save_checkpoint().

        Args:
            path: Save directory. Defaults to Weights/{hierarchy}/checkpoint-{step}.
        """
        if path is None:
            if hasattr(self, "run_manager"):
                path = self.run_manager.checkpoint_path(self.global_step)
            else:
                path = os.path.join(
                    self.config.output_dir, f"checkpoint-{self.global_step}"
                )
        if self.accelerator.is_main_process:
            os.makedirs(path, exist_ok=True)
            unwrapped = self.accelerator.unwrap_model(self.model)
            if hasattr(unwrapped, "save_pretrained"):
                unwrapped.save_pretrained(path)
                self._save_extra_trainable(path)
                logger.info(f"[SAVE] PEFT model saved to {path}")
            else:
                model_path = os.path.join(path, "model.pt")
                torch.save(unwrapped.state_dict(), model_path)
                logger.info(f"[SAVE] Model weights saved to {model_path}")
            self.config.save_yaml(os.path.join(path, "config.yaml"))
            logger.info(f"[SAVE] Checkpoint at step {self.global_step} → {path}")
        self._fire_callbacks("on_save", checkpoint_path=path)

    def save_checkpoint(self, path: Optional[str] = None):
        """Save full training checkpoint (model + optimizer + scheduler + state).

        This is the full checkpoint used for training resumption via
        ``resume``. It restores parameters, optimizer, scheduler and progress
        counters. Data-loader ordering and random generator states are not saved.

        Args:
            path: Save directory. Defaults to Weights/{hierarchy}/checkpoint-{step}.
        """
        if path is None:
            if hasattr(self, "run_manager"):
                path = self.run_manager.checkpoint_path(self.global_step)
            else:
                path = os.path.join(
                    self.config.output_dir, f"checkpoint-{self.global_step}"
                )
        if self.accelerator.is_main_process:
            os.makedirs(path, exist_ok=True)
            unwrapped = self.accelerator.unwrap_model(self.model)
            if hasattr(unwrapped, "save_pretrained"):
                unwrapped.save_pretrained(path)
                self._save_extra_trainable(path)
            else:
                torch.save(unwrapped.state_dict(), os.path.join(path, "model.pt"))
            training_state = {
                "global_step": self.global_step,
                "current_epoch": self.current_epoch,
                "completed_sft_epochs": self._completed_sft_epochs,
                "completed_on_policy_epochs": self._completed_on_policy_epochs,
                "optimizer_state_dict": self.optimizer.state_dict(),
                "lr_scheduler_state_dict": self.lr_scheduler.state_dict(),
                "log_history": dict(self.log_history),
            }
            from .callbacks import CheckpointCallback

            for cb in self.callbacks:
                if isinstance(cb, CheckpointCallback):
                    training_state["best_metric_value"] = cb.best_metric_value
                    break
            torch.save(training_state, os.path.join(path, "training_state.pt"))
            self.config.save_yaml(os.path.join(path, "config.yaml"))
            logger.info(
                f"[SAVE] Full checkpoint at step {self.global_step} (epoch {self.current_epoch}) → {path}"
            )
        self._fire_callbacks("on_save", checkpoint_path=path)

    def load_checkpoint(self, path: str):
        """Load a full training checkpoint for resumption.

        Restores model weights, optimizer state, LR scheduler state,
        global_step, and current_epoch from a checkpoint created by
        ``save_checkpoint()``.

        Args:
            path: Checkpoint directory (must contain model.pt or PEFT files
                  and training_state.pt).
        """
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Checkpoint directory not found: {path}")
        logger.info(f"[LOAD] Resuming from checkpoint: {path}")
        unwrapped = self.accelerator.unwrap_model(self.model)
        if hasattr(unwrapped, "load_adapter"):
            unwrapped.load_adapter(path, adapter_name="default")
            logger.info(f"[LOAD] PEFT adapter loaded from {path}")
        else:
            model_pt = os.path.join(path, "model.pt")
            if not os.path.exists(model_pt):
                raise FileNotFoundError(
                    f"model.pt not found in checkpoint dir: {path}. Contents: {os.listdir(path)}"
                )
            sd = torch.load(model_pt, map_location="cpu", weights_only=False)
            unwrapped.load_state_dict(sd)
            logger.info(f"[LOAD] Model weights loaded from {model_pt}")
        state_path = os.path.join(path, "training_state.pt")
        if os.path.exists(state_path):
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            self.global_step = state["global_step"]
            self.current_epoch = state["current_epoch"]
            self._resume_step = state["global_step"]
            self._completed_sft_epochs = state.get("completed_sft_epochs", 0)
            self._completed_on_policy_epochs = state.get(
                "completed_on_policy_epochs", 0
            )
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
            horizon_based = not isinstance(
                self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            )
            if (
                getattr(self.config, "resume_reset_lr_scheduler", False)
                and horizon_based
            ):
                for group, base_lr in zip(
                    self.optimizer.param_groups, self.lr_scheduler.base_lrs
                ):
                    group["lr"] = base_lr
                self.lr_scheduler.last_epoch = -1
                for _ in range(int(state["global_step"])):
                    self.lr_scheduler.step()
                logger.info(
                    f"[LOAD] resume_reset_lr_scheduler=True — rebuilt the LR schedule for the new horizon and fast-forwarded {state['global_step']} steps (lr={self.optimizer.param_groups[0]['lr']:.2e})"
                )
            else:
                self.lr_scheduler.load_state_dict(state["lr_scheduler_state_dict"])
                if getattr(self.config, "resume_reset_lr_scheduler", False):
                    logger.info(
                        f"[LOAD] resume_reset_lr_scheduler=True ignored: {type(self.lr_scheduler).__name__} is not horizon-based, so its restored state is already correct for a longer run"
                    )
            if "log_history" in state:
                for k, v in state["log_history"].items():
                    self.log_history[k] = v
                logger.info(
                    f"[LOAD] Restored log_history ({len(state['log_history'])} keys)"
                )
            if "best_metric_value" in state:
                from .callbacks import CheckpointCallback

                for cb in self.callbacks:
                    if isinstance(cb, CheckpointCallback):
                        cb.best_metric_value = state["best_metric_value"]
                        logger.info(
                            f"[LOAD] Restored best_metric_value={state['best_metric_value']:.6f}"
                        )
                        break
            logger.info(
                f"[LOAD] Training state restored: global_step={self.global_step}, current_epoch={self.current_epoch}, sft_epochs={self._completed_sft_epochs}, on_policy_epochs={self._completed_on_policy_epochs}, lr={self.optimizer.param_groups[0]['lr']:.2e}"
            )
        else:
            logger.warning(
                f"[LOAD] No training_state.pt in {path}. Model weights loaded, but optimizer/scheduler/step NOT restored. Training will start from step 0."
            )

    def _copy_extra_trainable_from_checkpoint(self, dest_dir: str):
        """Fallback: copy extra_trainable.safetensors from latest checkpoint.

        If _save_extra_trainable failed to produce the file (due to PEFT
        internal state issues), try to recover it from the most recent
        checkpoint subdirectory which should have a valid copy.
        """
        import glob
        import shutil

        weights_dir = dest_dir
        if hasattr(self, "run_manager"):
            weights_dir = self.run_manager.weights_dir
        ckpt_dirs = sorted(glob.glob(os.path.join(weights_dir, "checkpoint-*")))
        for ckpt_dir in reversed(ckpt_dirs):
            src = os.path.join(ckpt_dir, "extra_trainable.safetensors")
            if os.path.exists(src):
                dst = os.path.join(dest_dir, "extra_trainable.safetensors")
                shutil.copy2(src, dst)
                logger.info(
                    f"[SAVE] Copied extra_trainable.safetensors from {ckpt_dir} → {dest_dir} (checkpoint fallback)"
                )
                return True
        logger.warning(
            f"[SAVE] No checkpoint with extra_trainable.safetensors found under {weights_dir}. Cannot recover channel-replacement layers."
        )
        return False

    def save_best_model(self):
        """Save the best model to a well-known location in Weights/."""
        if hasattr(self, "run_manager"):
            path = self.run_manager.best_model_path()
        else:
            path = os.path.join(self.config.output_dir, "best_model.pt")
        if self.accelerator.is_main_process:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            unwrapped = self.accelerator.unwrap_model(self.model)
            if hasattr(unwrapped, "save_pretrained"):
                save_dir = os.path.dirname(path)
                unwrapped.save_pretrained(save_dir)
                self._save_extra_trainable(save_dir)
                extra_file = os.path.join(save_dir, "extra_trainable.safetensors")
                if self._find_unfreeze_names() and (not os.path.exists(extra_file)):
                    logger.warning(
                        "[SAVE] extra_trainable.safetensors missing after save_best_model — attempting checkpoint fallback"
                    )
                    self._copy_extra_trainable_from_checkpoint(save_dir)
                logger.info(
                    f"[SAVE] Best PEFT model at step {self.global_step} → {save_dir}"
                )
            else:
                torch.save(unwrapped.state_dict(), path)
                logger.info(f"[SAVE] Best model at step {self.global_step} → {path}")

    def _fire_callbacks(self, event: str, **kwargs):
        """Dispatch an event to all registered callbacks."""
        for cb in self.callbacks:
            handler = getattr(cb, event, None)
            if handler is not None:
                handler(self, **kwargs)

    def _log_metrics(self, metrics: Dict[str, Any]):
        """Log metrics and dispatch to callbacks."""
        for k, v in metrics.items():
            self.log_history[k].append(v)
        self._fire_callbacks("on_log", logs=metrics)
