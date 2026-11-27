"""Multi-horizon evaluation engine for PDE foundation models."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from . import metrics as M
from solver_teacher.losses.statistics import energy_spectrum

logger = logging.getLogger(__name__)


class EvaluationEngine:
    """Runs autoregressive rollouts at multiple horizons and computes metrics.

    Parameters
    ----------
    horizons : list of int
        Evaluation horizons, e.g. ``[10, 50, 200]``.
    metric_names : list of str
        Metric names to compute. Supported: ``"rmse"``, ``"sobolev_h1"``,
        ``"energy_spectrum"``, ``"vpt"``.
    channel_weights : sequence of float, optional
        When set, ``eval_{H}_rmse_weighted`` is reported in addition to
        ``eval_{H}_rmse``, with the same channel weights as the loss. If a channel
        has weight zero it is not trained, so use the weighted metric as
        ``save_best_metric`` in that case.
    """

    METRIC_FNS = {
        "rmse": M.rmse,
        "sobolev_h1": M.sobolev_h1_error,
        "energy_spectrum": M.energy_spectrum_error,
    }

    def __init__(
        self,
        horizons: List[int] = None,
        metric_names: List[str] = None,
        channel_weights: Optional[List[float]] = None,
    ):
        from solver_teacher.losses.channel_weights import parse_channel_weights

        self.horizons = horizons or [10, 50, 200]
        self.metric_names = metric_names or ["rmse"]
        self.channel_weights = parse_channel_weights(channel_weights)

    @torch.no_grad()
    def evaluate(
        self,
        model,
        eval_data: torch.Tensor,
        solver=None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, float]:
        """Evaluate model on trajectory data.

        Args:
            model: PDEFoundationModel (must have ``.forward()``).
            eval_data: ``[N, T, C, *spatial]`` reference trajectories.
            solver: Optional solver for on-the-fly reference generation.
            device: Device for evaluation.

        Returns:
            Dict of ``"eval_{horizon}_{metric}" → value``.
        """
        model.eval()
        if device is None:
            device = next(model.parameters()).device

        results = {}
        T_max = eval_data.shape[1] - 1

        for horizon in self.horizons:
            H = min(horizon, T_max)
            if H <= 0:
                continue

            # Initial conditions
            u0 = eval_data[:, 0].to(device)  # [N, C, *spatial]
            ref = eval_data[:, 1 : H + 1].to(device)  # [N, H, C, *spatial]

            # Autoregressive rollout
            pred_frames = []
            u = u0
            for t in range(H):
                u = model(u)
                pred_frames.append(u)
            pred = torch.stack(pred_frames, dim=1)  # [N, H, C, *spatial]

            # Compute metrics
            for metric_name in self.metric_names:
                if metric_name == "vpt":
                    val = M.valid_prediction_time(pred, ref)
                elif metric_name in self.METRIC_FNS:
                    # Sobolev & energy_spectrum expect [B, C, *spatial] not
                    # [B, T, C, *spatial] — flatten time into batch dim.
                    if metric_name in ("sobolev_h1", "energy_spectrum"):
                        B_t, T_t = pred.shape[:2]
                        spatial = pred.shape[3:]
                        p_flat = pred.reshape(B_t * T_t, pred.shape[2], *spatial)
                        g_flat = ref.reshape(B_t * T_t, ref.shape[2], *spatial)
                        val = self.METRIC_FNS[metric_name](p_flat, g_flat).item()
                    else:
                        val = self.METRIC_FNS[metric_name](pred, ref).item()
                else:
                    continue
                key = f"eval_{H}_{metric_name}"
                results[key] = val

                # Channel-weighted RMSE, reported next to the unweighted one.
                if metric_name == "rmse" and self.channel_weights is not None:
                    from solver_teacher.losses.channel_weights import (
                        apply_channel_weights,
                    )

                    # pred/ref are [N, T, C, *spatial]; fold time into batch so
                    # the channel axis is where apply_channel_weights expects.
                    spatial = pred.shape[3:]
                    err = (pred - ref).reshape(-1, pred.shape[2], *spatial) ** 2
                    results[f"eval_{H}_rmse_weighted"] = float(
                        torch.sqrt(apply_channel_weights(err, self.channel_weights))
                    )

            logger.info(
                f"Eval horizon={H}: "
                + ", ".join(
                    f"{k}={v:.6f}"
                    for k, v in results.items()
                    if k.startswith(f"eval_{H}_")
                )
            )

        model.train()
        return results

    @classmethod
    def from_config(cls, config) -> "EvaluationEngine":
        return cls(
            horizons=config.eval_horizons,
            metric_names=config.eval_metrics,
            channel_weights=getattr(config, "loss_channel_weights", None),
        )

    @staticmethod
    def compute_trajectory_metrics(
        pred_traj: torch.Tensor,
        target_traj: torch.Tensor,
        metric_names: List[str] | None = None,
    ) -> Dict[str, object]:
        """Compute comprehensive metrics on a trajectory pair.

        Args:
            pred_traj: ``[B, T, C, *spatial]`` predicted trajectory.
            target_traj: ``[B, T, C, *spatial]`` reference trajectory.
            metric_names: Metrics to include.  Default: all available.

        Returns:
            Dict with scalar metrics and per-step arrays.
        """
        metric_names = metric_names or ["rmse", "sobolev_h1", "energy_spectrum", "vpt"]
        T = pred_traj.shape[1]
        result: Dict[str, object] = {"num_steps": T}

        # Per-step curves
        mse_curve = M.per_step_mse(pred_traj, target_traj)
        rmse_curve = torch.sqrt(mse_curve)
        result["mse_per_step"] = mse_curve.cpu().numpy()
        result["rmse_per_step"] = rmse_curve.cpu().numpy()

        # Aggregate scalars
        if "rmse" in metric_names:
            result["rmse"] = float(M.rmse(pred_traj, target_traj).item())
        if "sobolev_h1" in metric_names:
            # Flatten time into batch for the metric: [B*T, C, *spatial]
            B, T_len, C = pred_traj.shape[:3]
            spatial = pred_traj.shape[3:]
            p_flat = pred_traj.reshape(B * T_len, C, *spatial)
            t_flat = target_traj.reshape(B * T_len, C, *spatial)
            result["sobolev_h1"] = float(M.sobolev_h1_error(p_flat, t_flat).item())
        if "energy_spectrum" in metric_names:
            B, T_len, C = pred_traj.shape[:3]
            spatial = pred_traj.shape[3:]
            p_flat = pred_traj.reshape(B * T_len, C, *spatial)
            t_flat = target_traj.reshape(B * T_len, C, *spatial)
            result["energy_spectrum_error"] = float(
                M.energy_spectrum_error(p_flat, t_flat).item()
            )
            # Also save the actual spectra for plotting
            result["pred_spectrum"] = energy_spectrum(p_flat).mean(dim=0).cpu().numpy()
            result["target_spectrum"] = (
                energy_spectrum(t_flat).mean(dim=0).cpu().numpy()
            )
        if "vpt" in metric_names:
            result["vpt"] = M.valid_prediction_time(pred_traj, target_traj)

        return result

    @staticmethod
    def format_report(
        all_metrics: Dict[str, float],
        traj_metrics: Dict[str, object] | None = None,
    ) -> str:
        """Format evaluation metrics as a human-readable table string.

        Args:
            all_metrics: ``{"eval_{h}_{metric}": value}`` from ``evaluate()``.
            traj_metrics: Optional detailed trajectory metrics from
                ``compute_trajectory_metrics()``.

        Returns:
            Multi-line report string.
        """
        lines = []
        lines.append("=" * 60)
        lines.append("  Evaluation Report")
        lines.append("=" * 60)

        # Group by horizon
        horizons: Dict[int, Dict[str, float]] = {}
        for key, val in sorted(all_metrics.items()):
            parts = key.split("_")
            if len(parts) >= 3 and parts[0] == "eval":
                h = int(parts[1])
                metric = "_".join(parts[2:])
                horizons.setdefault(h, {})[metric] = val

        if horizons:
            # Header
            metrics_list = sorted(set(m for hm in horizons.values() for m in hm))
            header = f"  {'Horizon':>8s}" + "".join(f"  {m:>16s}" for m in metrics_list)
            lines.append(header)
            lines.append("  " + "-" * (len(header) - 2))
            for h in sorted(horizons):
                row = f"  {h:>8d}"
                for m in metrics_list:
                    v = horizons[h].get(m, float("nan"))
                    row += f"  {v:>16.6f}"
                lines.append(row)

        if traj_metrics:
            lines.append("")
            lines.append("  Trajectory-Level Summary")
            lines.append("  " + "-" * 40)
            for key in ("rmse", "sobolev_h1", "energy_spectrum_error", "vpt"):
                if key in traj_metrics:
                    lines.append(f"    {key:>24s}: {traj_metrics[key]:.6f}")
            if "mse_per_step" in traj_metrics:
                mse = traj_metrics["mse_per_step"]
                lines.append(f"    {'mse_step_1':>24s}: {mse[0]:.6f}")
                lines.append(f"    {'mse_step_final':>24s}: {mse[-1]:.6f}")
                lines.append(f"    {'mse_mean':>24s}: {float(np.mean(mse)):.6f}")
                growth = float(mse[-1]) / max(float(mse[0]), 1e-12)
                lines.append(f"    {'mse_growth_factor':>24s}: {growth:.1f}x")

        lines.append("=" * 60)
        return "\n".join(lines)

    @staticmethod
    def save_report(
        output_dir: str | Path,
        all_metrics: Dict[str, float],
        traj_metrics: Dict[str, object] | None = None,
        pred_traj: torch.Tensor | None = None,
        target_traj: torch.Tensor | None = None,
    ) -> Dict[str, Path]:
        """Save evaluation report: metrics JSON, text report, and plots.

        Args:
            output_dir: Directory to write report files.
            all_metrics: ``{"eval_{h}_{metric}": value}`` from ``evaluate()``.
            traj_metrics: Optional trajectory metrics from
                ``compute_trajectory_metrics()``.
            pred_traj: ``[B, T, C, *spatial]`` for plots (optional).
            target_traj: ``[B, T, C, *spatial]`` for plots (optional).

        Returns:
            Dict mapping file type names to their paths.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved: Dict[str, Path] = {}

        # 1. Metrics JSON
        json_data = dict(all_metrics)
        if traj_metrics:
            for k, v in traj_metrics.items():
                if isinstance(v, np.ndarray):
                    json_data[k] = v.tolist()
                elif isinstance(v, (int, float, str)):
                    json_data[k] = v
        metrics_path = output_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(json_data, f, indent=2)
        saved["metrics_json"] = metrics_path

        # 2. Text report
        report_text = EvaluationEngine.format_report(all_metrics, traj_metrics)
        report_path = output_dir / "eval_report.txt"
        report_path.write_text(report_text)
        saved["report_txt"] = report_path

        # 3. Plots (only if trajectories provided and stats available)
        if traj_metrics and "mse_per_step" in traj_metrics:
            try:
                from solver_teacher.visualization.plotting import (
                    plot_mse_curve,
                    plot_energy_spectrum,
                )

                mse = traj_metrics["mse_per_step"]
                mse_path = output_dir / "mse_curve.png"
                plot_mse_curve(mse, str(mse_path))
                saved["mse_curve"] = mse_path

                if (
                    "pred_spectrum" in traj_metrics
                    and "target_spectrum" in traj_metrics
                ):
                    spec_path = output_dir / "energy_spectrum.png"
                    plot_energy_spectrum(
                        traj_metrics["pred_spectrum"],
                        traj_metrics["target_spectrum"],
                        str(spec_path),
                    )
                    saved["energy_spectrum_plot"] = spec_path

            except ImportError:
                logger.warning("visualization.plotting not available — skipping plots.")

        return saved
