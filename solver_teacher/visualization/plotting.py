import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import logging
import os
import subprocess
import sys
import tempfile


logger = logging.getLogger(__name__)


# Prefer headless EGL rendering for VTK; must be set before vedo is imported.
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")

# Optional 3D volume renderers.
try:
    import vedo
    from vedo import Volume, Plotter, Text2D

    VEDO_AVAILABLE = True
except ImportError:
    VEDO_AVAILABLE = False

try:
    from vape4d import render as vape4d_render

    VAPE4D_AVAILABLE = True
except ImportError:
    VAPE4D_AVAILABLE = False


# A broken offscreen GL stack can abort() inside VTK (not catchable in Python)
# or render blank frames, so vedo is first probed in a subprocess.
# None = not probed yet, True = usable, False = disabled for this run.
_VEDO_GL_OK = None
_GL_PROBE_TIMEOUT_S = 120
# Blank or partial probe images are far smaller than a real render.
_GL_PROBE_MIN_BYTES = 20_000

_GL_PROBE_SRC = """
import os, sys
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")
import numpy as np
from vedo import Volume, Plotter
out = sys.argv[1]
rng = np.random.default_rng(0)
vol = np.abs(rng.standard_normal((24, 24, 24))).astype(np.float32)
plt = Plotter(offscreen=True, size=(320, 240))
v = Volume(vol)
v.cmap("hot")
v.alpha([0.0, 0.4, 1.0])
plt.add(v)
plt.show()
plt.screenshot(out)
plt.close()
sys.exit(0)
"""


def vedo_gl_available(force: bool = False) -> bool:
    """True if offscreen GL rendering works on this machine.

    Runs the probe **out of process**, once per process, and caches the answer.
    A child that aborts, crashes, hangs or returns a degenerate image marks the
    vedo path unusable for the rest of the run; the caller then falls back to
    vape4d or skips the 3D panel.

    Args:
        force: Probe again even if the answer is cached.
    """
    global _VEDO_GL_OK
    if not VEDO_AVAILABLE:
        return False
    if _VEDO_GL_OK is not None and not force:
        return _VEDO_GL_OK

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "gl_probe.png")
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _GL_PROBE_SRC, out],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=_GL_PROBE_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            _VEDO_GL_OK = False
            logger.warning(
                f"Offscreen GL probe timed out after {_GL_PROBE_TIMEOUT_S}s — "
                f"disabling vedo 3D rendering for this run. Training is unaffected."
            )
            return False
        except Exception as exc:  # pragma: no cover
            _VEDO_GL_OK = False
            logger.warning(
                f"Offscreen GL probe could not run ({exc}) — "
                f"disabling vedo 3D rendering for this run."
            )
            return False

        if proc.returncode != 0:
            _VEDO_GL_OK = False
            tail = (
                (proc.stderr or b"").decode(errors="replace").strip().splitlines()[-3:]
            )
            logger.warning(
                f"Offscreen GL probe failed (exit {proc.returncode}"
                f"{', SIGABRT' if proc.returncode == -6 else ''}) — disabling vedo 3D "
                f"rendering for this run. Training is unaffected. Child stderr: {tail}"
            )
            return False

        size = os.path.getsize(out) if os.path.exists(out) else 0
        if size < _GL_PROBE_MIN_BYTES:
            _VEDO_GL_OK = False
            logger.warning(
                f"Offscreen GL probe rendered a degenerate {size} B image "
                f"(< {_GL_PROBE_MIN_BYTES} B) — this node's GL stack produces blank "
                f"frames. Disabling vedo 3D rendering for this run."
            )
            return False

    _VEDO_GL_OK = True
    logger.info("Offscreen GL probe passed; vedo 3D rendering enabled.")
    return True


def plot_frame_comparison(
    reference: np.ndarray,
    prediction: np.ndarray,
    step_idx: int,
    save_path: str,
    channel_idx: int = 0,
    dpi: int = 150,
    title_prefix: str = "",
    teacher_prediction: np.ndarray | None = None,
):
    """Plot [Reference | (Teacher) | Prediction | Difference] for a single timestep.

    Supports both 2D ``[C, H, W]`` and 3D ``[C, D, H, W]`` data.  For 3D data,
    central orthogonal slices (XY, XZ, YZ) are plotted and optionally a vedo
    volume rendering is generated.

    When ``teacher_prediction`` is provided (SaT training), a fourth panel
    showing the teacher's output is inserted between Reference and Prediction,
    producing a 4-column layout.  MSE is shown for both ``teacher vs ref`` and
    ``pred vs ref``.

    Args:
        reference: ``[C, H, W]`` or ``[C, D, H, W]`` numpy array.
        prediction: ``[C, H, W]`` or ``[C, D, H, W]`` numpy array.
        step_idx: Time step index for the title.
        save_path: File path for the saved figure.
        channel_idx: Which channel to visualize.
        dpi: Figure resolution (default 150; use lower e.g. 72 to save storage).
        title_prefix: Optional prefix for figure title (e.g. ``"Train "`` or ``"Valid "``).
        teacher_prediction: Optional ``[C, ...]`` numpy array — teacher's
            autoregressive prediction at the same step.
    """
    if reference.ndim == 4:
        _plot_frame_comparison_3d(
            reference,
            prediction,
            step_idx,
            save_path,
            channel_idx=channel_idx,
            dpi=dpi,
            title_prefix=title_prefix,
            teacher_prediction=teacher_prediction,
        )
        return

    ref = reference[channel_idx]
    pred = prediction[channel_idx]
    diff = ref - pred
    mse_pred = float(np.mean(diff**2))

    has_teacher = teacher_prediction is not None
    if has_teacher:
        teacher = teacher_prediction[channel_idx]
        diff_teacher = ref - teacher
        mse_teacher = float(np.mean(diff_teacher**2))
        vmin = min(ref.min(), pred.min(), teacher.min())
        vmax = max(ref.max(), pred.max(), teacher.max())
    else:
        vmin = min(ref.min(), pred.min())
        vmax = max(ref.max(), pred.max())

    diff_max = max(abs(diff.min()), abs(diff.max()))

    ncols = 4 if has_teacher else 3
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5))

    col = 0
    im0 = axes[col].imshow(ref, cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="lower")
    axes[col].set_title(f"Reference (t={step_idx})", fontsize=13)
    plt.colorbar(im0, ax=axes[col], fraction=0.046, pad=0.04)
    col += 1

    if has_teacher:
        im_t = axes[col].imshow(
            teacher, cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="lower"
        )
        axes[col].set_title(
            f"Teacher (t={step_idx})\nMSE vs Ref: {mse_teacher:.6f}", fontsize=12
        )
        plt.colorbar(im_t, ax=axes[col], fraction=0.046, pad=0.04)
        col += 1

    im1 = axes[col].imshow(pred, cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="lower")
    axes[col].set_title(f"Prediction (t={step_idx})", fontsize=13)
    plt.colorbar(im1, ax=axes[col], fraction=0.046, pad=0.04)
    col += 1

    im2 = axes[col].imshow(
        diff,
        cmap="coolwarm",
        vmin=-diff_max if diff_max > 0 else -1,
        vmax=diff_max if diff_max > 0 else 1,
        origin="lower",
    )
    axes[col].set_title(f"Difference — MSE: {mse_pred:.6f}", fontsize=13)
    plt.colorbar(im2, ax=axes[col], fraction=0.046, pad=0.04)

    if has_teacher:
        suptitle = (
            f"{title_prefix}Step {step_idx} — "
            f"Teacher MSE={mse_teacher:.6f}, Student MSE={mse_pred:.6f}"
        )
    else:
        suptitle = f"{title_prefix}Step {step_idx} — MSE = {mse_pred:.6f}"
    fig.suptitle(suptitle, fontsize=15, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_mse_curve(mse_per_step: np.ndarray, save_path: str):
    """Plot MSE across rollout steps with stats annotation.

    Args:
        mse_per_step: ``[T]`` array of MSE values per step.
        save_path: File path for the saved figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    steps = np.arange(1, len(mse_per_step) + 1)

    ax.plot(steps, mse_per_step, "o-", linewidth=2, markersize=4, color="tab:blue")
    ax.set_xlabel("Rollout Step", fontsize=12)
    ax.set_ylabel("MSE", fontsize=12)
    ax.set_title("MSE Across Autoregressive Rollout Steps", fontsize=14)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    growth = float(mse_per_step[-1]) / max(float(mse_per_step[0]), 1e-12)
    stats_text = (
        f"Initial MSE: {mse_per_step[0]:.6f}\n"
        f"Final MSE:   {mse_per_step[-1]:.6f}\n"
        f"Mean MSE:    {np.mean(mse_per_step):.6f}\n"
        f"Growth:      {growth:.1f}×"
    )
    bbox_props = dict(boxstyle="round,pad=0.5", fc="white", ec="gray", alpha=0.9)
    ax.text(
        0.02,
        0.98,
        stats_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=bbox_props,
    )

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    train_losses: list,
    valid_losses: list | None = None,
    learning_rates: list | None = None,
    output_norms: list | None = None,
    rollout_horizons: list | None = None,
    save_path: str | None = None,
    title_prefix: str = "",
):
    """Plot training curves: loss, learning rate schedule, and output norm.

    Generates a vertically stacked multi-panel figure. Panels are added
    based on which data lists are provided.

    Args:
        train_losses: Per-epoch (or per-iteration) training loss values.
        valid_losses: Per-epoch validation loss values.  If ``None`` or empty,
            only the training loss is shown.  Plotted on a secondary y-axis
            (right) since units may differ (e.g. RMSE vs MSE).
        learning_rates: Learning rate at each epoch/iteration.
        output_norms: Network output L2 norm at each epoch/iteration.
        rollout_horizons: Rollout horizon K at each epoch/iteration.  Plotted
            on a secondary y-axis (right) in the learning-rate panel.
        save_path: File path for the saved figure.  Parent dirs are created
            automatically.  If ``None``, the figure is not saved.
        title_prefix: Optional string prepended to subplot titles
            (e.g. ``"SFT "`` or ``"SaT "``).
    """
    num_plots = 1  # the loss panel is always present
    if learning_rates is not None and len(learning_rates) > 0:
        num_plots += 1
    if output_norms is not None and len(output_norms) > 0:
        num_plots += 1

    fig, axes = plt.subplots(num_plots, 1, figsize=(10, 5 * num_plots), squeeze=False)
    axes = axes.flatten()
    current = 0

    ax = axes[current]
    ax.plot(train_losses, label="Training Loss", linewidth=1.5, color="tab:blue")
    ax.set_xlabel("Epoch / Iteration")
    ax.set_ylabel("Training Loss", color="tab:blue")
    ax.set_yscale("log")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.grid(True, alpha=0.3)

    if valid_losses is not None and len(valid_losses) > 0:
        ax2 = ax.twinx()
        # Validation is logged less frequently; compute x-positions so points
        # are evenly spread across the training x-range.
        n_train = len(train_losses)
        n_valid = len(valid_losses)
        if n_valid == 1:
            val_x = [n_train - 1]
        else:
            val_x = np.linspace(0, n_train - 1, n_valid)
        ax2.plot(
            val_x,
            valid_losses,
            label="Validation RMSE",
            linewidth=1.5,
            color="tab:red",
            linestyle="--",
            marker="o",
            markersize=3,
        )
        ax2.set_ylabel("Validation RMSE", color="tab:red")
        ax2.set_yscale("log")
        ax2.tick_params(axis="y", labelcolor="tab:red")
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    else:
        ax.legend()

    ax.set_title(f"{title_prefix}Training and Validation Loss")
    current += 1

    if learning_rates is not None and len(learning_rates) > 0:
        ax = axes[current]
        ax.plot(
            learning_rates, label="Learning Rate", color="tab:orange", linewidth=1.5
        )
        ax.set_xlabel("Epoch / Iteration")
        ax.set_ylabel("Learning Rate", color="tab:orange")
        ax.set_yscale("log")
        ax.tick_params(axis="y", labelcolor="tab:orange")
        ax.grid(True, alpha=0.3)

        if rollout_horizons is not None and len(rollout_horizons) > 0:
            ax2 = ax.twinx()
            ax2.plot(
                rollout_horizons,
                label="Rollout Horizon K",
                color="tab:purple",
                linewidth=1.5,
                linestyle="-.",
                drawstyle="steps-post",
            )
            ax2.set_ylabel("Rollout Horizon K", color="tab:purple")
            ax2.tick_params(axis="y", labelcolor="tab:purple")
            if len(rollout_horizons) > 0:
                k_min = int(min(rollout_horizons))
                k_max = int(max(rollout_horizons))
                if k_max - k_min <= 20:
                    ax2.set_yticks(range(k_min, k_max + 1))
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, loc="center right")
        else:
            ax.legend()

        ax.set_title(f"{title_prefix}Learning Rate Schedule")
        current += 1

    if output_norms is not None and len(output_norms) > 0:
        ax = axes[current]
        ax.plot(output_norms, label="Output Norm", color="tab:green", linewidth=1.5)
        ax.set_xlabel("Epoch / Iteration")
        ax.set_ylabel("L2 Norm")
        ax.set_yscale("log")
        ax.set_title(f"{title_prefix}Network Output Norm")
        ax.legend()
        ax.grid(True, alpha=0.3)
        current += 1

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.close(fig)


def plot_energy_spectrum(
    pred_spectrum: np.ndarray,
    target_spectrum: np.ndarray,
    save_path: str,
):
    """Plot energy spectrum comparison (prediction vs reference).

    Args:
        pred_spectrum: ``[n_bins]`` predicted energy spectrum.
        target_spectrum: ``[n_bins]`` reference energy spectrum.
        save_path: File path for the saved figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    k_bins = np.arange(len(pred_spectrum))
    ax.loglog(
        k_bins, target_spectrum, "-", linewidth=2, label="Reference", color="tab:blue"
    )
    ax.loglog(
        k_bins, pred_spectrum, "--", linewidth=2, label="Prediction", color="tab:orange"
    )
    ax.set_xlabel("Wavenumber bin", fontsize=12)
    ax.set_ylabel("Energy E(k)", fontsize=12)
    ax.set_title("Energy Spectrum: Prediction vs Reference", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_frame_comparison_3d(
    reference: np.ndarray,
    prediction: np.ndarray,
    step_idx: int,
    save_path: str,
    channel_idx: int = 0,
    dpi: int = 150,
    title_prefix: str = "",
    teacher_prediction: np.ndarray | None = None,
):
    """3D frame comparison via central orthogonal slices + optional vedo render.

    For **vector fields** (C >= 3), renders velocity magnitude as a background
    heatmap with in-plane quiver arrows overlaid on each slice.  For **scalar
    fields** (C == 1), falls back to the single-channel scalar rendering.

    Creates a matplotlib figure with 3 rows (XY, XZ, YZ slices) showing
    Reference, (Teacher,) Prediction, and Difference side-by-side.
    Additionally generates a vedo volume rendering if vedo is available.

    Args:
        reference: ``[C, D, H, W]`` numpy array.
        prediction: ``[C, D, H, W]`` numpy array.
        step_idx, save_path, channel_idx, dpi, title_prefix: same as 2D.
        teacher_prediction: Optional ``[C, D, H, W]`` numpy array.
    """
    if reference.shape[0] >= 3:
        _plot_frame_comparison_3d_vector(
            reference,
            prediction,
            step_idx,
            save_path,
            dpi=dpi,
            title_prefix=title_prefix,
            teacher_prediction=teacher_prediction,
        )
    else:
        _plot_frame_comparison_3d_scalar(
            reference,
            prediction,
            step_idx,
            save_path,
            channel_idx=channel_idx,
            dpi=dpi,
            title_prefix=title_prefix,
            teacher_prediction=teacher_prediction,
        )


def _plot_frame_comparison_3d_scalar(
    reference: np.ndarray,
    prediction: np.ndarray,
    step_idx: int,
    save_path: str,
    channel_idx: int = 0,
    dpi: int = 150,
    title_prefix: str = "",
    teacher_prediction: np.ndarray | None = None,
):
    """3D scalar-field comparison (single channel) via central orthogonal slices."""
    ref_ch = reference[channel_idx]  # [D, H, W]
    pred_ch = prediction[channel_idx]
    diff = ref_ch - pred_ch
    mse_pred = float(np.mean(diff**2))

    has_teacher = teacher_prediction is not None
    if has_teacher:
        teacher_ch = teacher_prediction[channel_idx]
        diff_teacher = ref_ch - teacher_ch
        mse_teacher = float(np.mean(diff_teacher**2))

    D, H, W = ref_ch.shape
    d_mid, h_mid, w_mid = D // 2, H // 2, W // 2

    slices = [
        (
            "XY (z={})".format(d_mid),
            ref_ch[d_mid, :, :],
            pred_ch[d_mid, :, :],
            diff[d_mid, :, :],
            teacher_ch[d_mid, :, :] if has_teacher else None,
            "X",
            "Y",
        ),
        (
            "XZ (y={})".format(h_mid),
            ref_ch[:, h_mid, :],
            pred_ch[:, h_mid, :],
            diff[:, h_mid, :],
            teacher_ch[:, h_mid, :] if has_teacher else None,
            "X",
            "Z",
        ),
        (
            "YZ (x={})".format(w_mid),
            ref_ch[:, :, w_mid],
            pred_ch[:, :, w_mid],
            diff[:, :, w_mid],
            teacher_ch[:, :, w_mid] if has_teacher else None,
            "Y",
            "Z",
        ),
    ]

    ncols = 4 if has_teacher else 3
    nrows = 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))

    for row, (label, ref_s, pred_s, diff_s, teach_s, xl, yl) in enumerate(slices):
        vmin_data = min(ref_s.min(), pred_s.min())
        vmax_data = max(ref_s.max(), pred_s.max())
        if has_teacher:
            vmin_data = min(vmin_data, teach_s.min())
            vmax_data = max(vmax_data, teach_s.max())
        diff_max = max(abs(diff_s.min()), abs(diff_s.max()), 1e-12)

        col = 0
        im = axes[row, col].imshow(
            ref_s.T, cmap="RdBu_r", vmin=vmin_data, vmax=vmax_data, origin="lower"
        )
        axes[row, col].set_title(f"Reference {label}", fontsize=11)
        axes[row, col].set_xlabel(xl, fontsize=9)
        axes[row, col].set_ylabel(yl, fontsize=9)
        plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)
        col += 1

        if has_teacher:
            im = axes[row, col].imshow(
                teach_s.T, cmap="RdBu_r", vmin=vmin_data, vmax=vmax_data, origin="lower"
            )
            slice_mse_t = float(np.mean((ref_s - teach_s) ** 2))
            axes[row, col].set_title(
                f"Teacher {label}\nMSE: {slice_mse_t:.6f}", fontsize=10
            )
            axes[row, col].set_xlabel(xl, fontsize=9)
            axes[row, col].set_ylabel(yl, fontsize=9)
            plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)
            col += 1

        im = axes[row, col].imshow(
            pred_s.T, cmap="RdBu_r", vmin=vmin_data, vmax=vmax_data, origin="lower"
        )
        axes[row, col].set_title(f"Prediction {label}", fontsize=11)
        axes[row, col].set_xlabel(xl, fontsize=9)
        axes[row, col].set_ylabel(yl, fontsize=9)
        plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)
        col += 1

        im = axes[row, col].imshow(
            diff_s.T, cmap="coolwarm", vmin=-diff_max, vmax=diff_max, origin="lower"
        )
        slice_mse = float(np.mean(diff_s**2))
        axes[row, col].set_title(f"Diff {label} — MSE: {slice_mse:.6f}", fontsize=11)
        axes[row, col].set_xlabel(xl, fontsize=9)
        axes[row, col].set_ylabel(yl, fontsize=9)
        plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)

    if has_teacher:
        suptitle = (
            f"{title_prefix}Step {step_idx} (3D slices) — "
            f"Teacher MSE={mse_teacher:.6f}, Student MSE={mse_pred:.6f}"
        )
    else:
        suptitle = f"{title_prefix}Step {step_idx} (3D slices) — MSE = {mse_pred:.6f}"
    fig.suptitle(suptitle, fontsize=15, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    if VEDO_AVAILABLE or VAPE4D_AVAILABLE:
        render_path = save_path.replace(".png", "_3d_render.png")
        _render_3d_volume(
            reference[channel_idx],
            prediction[channel_idx],
            step_idx,
            render_path,
            title_prefix=title_prefix,
        )


# Velocity channels that lie in each slice plane. Data layout is ``[C, D, H, W]``
# with ``ch_i = velocity along spatial axis i`` (Exponax convention):
#   - D = spatial axis 0 ("Z"), H = axis 1 ("X"), W = axis 2 ("Y")
#   XY-slice (fix D): in-plane axes are (H, W) → channels (1, 2)
#   XZ-slice (fix H): in-plane axes are (D, W) → channels (0, 2)
#   YZ-slice (fix W): in-plane axes are (D, H) → channels (0, 1)
_SLICE_INPLANE = {
    "XY": (1, 2),
    "XZ": (0, 2),
    "YZ": (0, 1),
}


def _add_quiver_overlay(
    ax, u_plane: np.ndarray, v_plane: np.ndarray, max_arrows: int = 20
):
    """Overlay subsampled quiver arrows on a 2D axes.

    The axes must already have an ``imshow(data.T, origin='lower')`` so that
    image x = data axis-0 index and image y = data axis-1 index.

    Args:
        ax: matplotlib Axes.
        u_plane: ``[N1, N2]`` velocity component along data axis 0 (image x).
        v_plane: ``[N1, N2]`` velocity component along data axis 1 (image y).
        max_arrows: Target arrow count per axis (subsampling factor).
    """
    N1, N2 = u_plane.shape
    sub = max(1, min(N1, N2) // max_arrows)
    x_pos = np.arange(0, N1, sub)
    y_pos = np.arange(0, N2, sub)
    X, Y = np.meshgrid(x_pos, y_pos)
    # Transpose to meshgrid's [len(y_pos), len(x_pos)] layout.
    U = u_plane[::sub, ::sub].T
    V = v_plane[::sub, ::sub].T
    ax.quiver(
        X,
        Y,
        U,
        V,
        angles="xy",
        scale_units="xy",
        scale=None,
        color="white",
        alpha=0.7,
        width=0.003,
        headwidth=3,
    )


def _plot_frame_comparison_3d_vector(
    reference: np.ndarray,
    prediction: np.ndarray,
    step_idx: int,
    save_path: str,
    dpi: int = 150,
    title_prefix: str = "",
    teacher_prediction: np.ndarray | None = None,
):
    """3D vector-field comparison: velocity magnitude + in-plane quiver arrows.

    For each slice plane (XY, XZ, YZ), shows:
      - Velocity magnitude ``|v| = sqrt(vx² + vy² + vz²)`` as background heatmap
      - In-plane velocity components as subsampled quiver arrows

    Args:
        reference: ``[C, D, H, W]`` numpy array (C >= 3).
        prediction: ``[C, D, H, W]`` numpy array.
        step_idx, save_path, dpi, title_prefix: same as scalar version.
        teacher_prediction: Optional ``[C, D, H, W]`` numpy array.
    """
    ref_mag = np.sqrt(np.sum(reference[:3] ** 2, axis=0))
    pred_mag = np.sqrt(np.sum(prediction[:3] ** 2, axis=0))
    diff_vec = reference[:3] - prediction[:3]
    diff_mag = np.sqrt(np.sum(diff_vec**2, axis=0))
    mse_pred = float(np.mean(diff_vec**2))

    has_teacher = teacher_prediction is not None
    if has_teacher:
        teacher_mag = np.sqrt(np.sum(teacher_prediction[:3] ** 2, axis=0))
        diff_teacher_vec = reference[:3] - teacher_prediction[:3]
        mse_teacher = float(np.mean(diff_teacher_vec**2))

    D, H, W = ref_mag.shape
    d_mid, h_mid, w_mid = D // 2, H // 2, W // 2

    # (label, key, |ref|, |pred|, |diff|, |teacher|, ref_vec, pred_vec, teacher_vec)
    slices = []
    for label, skey, idx_fn in [
        (
            "XY (z={})".format(d_mid),
            "XY",
            lambda a: a[:, d_mid, :, :] if a.ndim == 4 else a[d_mid, :, :],
        ),
        (
            "XZ (y={})".format(h_mid),
            "XZ",
            lambda a: a[:, :, h_mid, :] if a.ndim == 4 else a[:, h_mid, :],
        ),
        (
            "YZ (x={})".format(w_mid),
            "YZ",
            lambda a: a[:, :, :, w_mid] if a.ndim == 4 else a[:, :, w_mid],
        ),
    ]:
        slices.append(
            (
                label,
                skey,
                idx_fn(ref_mag),
                idx_fn(pred_mag),
                idx_fn(diff_mag),
                idx_fn(teacher_mag) if has_teacher else None,
                idx_fn(reference[:3]),
                idx_fn(prediction[:3]),
                idx_fn(teacher_prediction[:3]) if has_teacher else None,
            )
        )

    _axis_labels = {"XY": ("X", "Y"), "XZ": ("X", "Z"), "YZ": ("Y", "Z")}

    ncols = 4 if has_teacher else 3
    nrows = 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))

    for row, (
        label,
        skey,
        ref_m,
        pred_m,
        diff_m,
        teach_m,
        ref_v,
        pred_v,
        teach_v,
    ) in enumerate(slices):
        xl, yl = _axis_labels[skey]
        ci, cj = _SLICE_INPLANE[skey]

        vmin_data = min(ref_m.min(), pred_m.min())
        vmax_data = max(ref_m.max(), pred_m.max())
        if has_teacher:
            vmin_data = min(vmin_data, teach_m.min())
            vmax_data = max(vmax_data, teach_m.max())
        diff_vmax = max(diff_m.max(), 1e-12)

        col = 0
        im = axes[row, col].imshow(
            ref_m.T, cmap="viridis", vmin=vmin_data, vmax=vmax_data, origin="lower"
        )
        _add_quiver_overlay(axes[row, col], ref_v[ci], ref_v[cj])
        axes[row, col].set_title(f"Reference {label}", fontsize=11)
        axes[row, col].set_xlabel(xl, fontsize=9)
        axes[row, col].set_ylabel(yl, fontsize=9)
        plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)
        col += 1

        if has_teacher:
            im = axes[row, col].imshow(
                teach_m.T,
                cmap="viridis",
                vmin=vmin_data,
                vmax=vmax_data,
                origin="lower",
            )
            _add_quiver_overlay(axes[row, col], teach_v[ci], teach_v[cj])
            slice_mse_t = float(np.mean((ref_m - teach_m) ** 2))
            axes[row, col].set_title(
                f"Teacher {label}\nMSE: {slice_mse_t:.6f}", fontsize=10
            )
            axes[row, col].set_xlabel(xl, fontsize=9)
            axes[row, col].set_ylabel(yl, fontsize=9)
            plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)
            col += 1

        im = axes[row, col].imshow(
            pred_m.T, cmap="viridis", vmin=vmin_data, vmax=vmax_data, origin="lower"
        )
        _add_quiver_overlay(axes[row, col], pred_v[ci], pred_v[cj])
        axes[row, col].set_title(f"Prediction {label}", fontsize=11)
        axes[row, col].set_xlabel(xl, fontsize=9)
        axes[row, col].set_ylabel(yl, fontsize=9)
        plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)
        col += 1

        im = axes[row, col].imshow(
            diff_m.T, cmap="hot", vmin=0, vmax=diff_vmax, origin="lower"
        )
        slice_mse = float(np.mean((ref_m - pred_m) ** 2))
        axes[row, col].set_title(f"Diff {label} — MSE: {slice_mse:.6f}", fontsize=11)
        axes[row, col].set_xlabel(xl, fontsize=9)
        axes[row, col].set_ylabel(yl, fontsize=9)
        plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)

    if has_teacher:
        suptitle = (
            f"{title_prefix}Step {step_idx} (3D velocity slices) — "
            f"Teacher MSE={mse_teacher:.6f}, Student MSE={mse_pred:.6f}"
        )
    else:
        suptitle = (
            f"{title_prefix}Step {step_idx} (3D velocity slices) — MSE = {mse_pred:.6f}"
        )
    fig.suptitle(suptitle, fontsize=15, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    ref_vol_mag = ref_mag.astype(np.float32)
    pred_vol_mag = pred_mag.astype(np.float32)
    if VEDO_AVAILABLE or VAPE4D_AVAILABLE:
        render_path = save_path.replace(".png", "_3d_render.png")
        _render_3d_volume(
            ref_vol_mag,
            pred_vol_mag,
            step_idx,
            render_path,
            title_prefix=title_prefix,
        )


def _render_3d_volume(
    ref_vol: np.ndarray,
    pred_vol: np.ndarray,
    step_idx: int,
    save_path: str,
    title_prefix: str = "",
):
    """Render a 3D volume comparison with vedo, falling back to vape4d.

    vedo is only used after :func:`vedo_gl_available` confirms that offscreen
    GL works on this node.
    """
    if VEDO_AVAILABLE and vedo_gl_available():
        ok = _render_3d_volume_comparison(
            ref_vol,
            pred_vol,
            step_idx,
            save_path,
            title_prefix=title_prefix,
        )
        if ok:
            return
    if VAPE4D_AVAILABLE:
        _render_3d_volume_vape4d(
            ref_vol,
            pred_vol,
            step_idx,
            save_path,
            title_prefix=title_prefix,
        )


def _render_3d_volume_comparison(
    ref_vol: np.ndarray,
    pred_vol: np.ndarray,
    step_idx: int,
    save_path: str,
    title_prefix: str = "",
):
    """Render 3D volume comparison (Reference | Prediction | Difference) using vedo.

    Args:
        ref_vol: ``[D, H, W]`` reference scalar field.
        pred_vol: ``[D, H, W]`` prediction scalar field.
        step_idx: Time step for labelling.
        save_path: Output image path.
        title_prefix: Optional title prefix.
    """
    if not VEDO_AVAILABLE:
        return False

    diff_vol = ref_vol - pred_vol
    mse = float(np.mean(diff_vol**2))

    # Render magnitudes so negative values are visible.
    ref_mag = np.abs(ref_vol).astype(np.float32)
    pred_mag = np.abs(pred_vol).astype(np.float32)
    diff_mag = np.abs(diff_vol).astype(np.float32)

    D, H, W = ref_vol.shape

    try:
        plotter = Plotter(
            shape=(1, 3), size=(2400, 800), offscreen=True, sharecam=False
        )
        vmin = min(ref_mag.min(), pred_mag.min())
        vmax = max(ref_mag.max(), pred_mag.max())

        cam_pos = (D * 2, H * 2, W * 2)
        focal_point = (D / 2, H / 2, W / 2)

        plotter.at(0)
        vol_ref = Volume(ref_mag)
        vol_ref.cmap("jet", vmin=vmin, vmax=vmax)
        vol_ref.alpha([0.0, 0.0, 0.3, 0.6, 0.9])
        plotter.add(vol_ref)
        plotter.add(
            Text2D(
                f"{title_prefix}Reference (t={step_idx})",
                pos="top-center",
                s=1.2,
                c="white",
                bg="darkgreen",
                alpha=0.8,
            )
        )
        plotter.add(vedo.Axes(vol_ref, xtitle="X", ytitle="Y", ztitle="Z"))
        plotter.camera.SetPosition(cam_pos)
        plotter.camera.SetFocalPoint(focal_point)

        plotter.at(1)
        vol_pred = Volume(pred_mag)
        vol_pred.cmap("jet", vmin=vmin, vmax=vmax)
        vol_pred.alpha([0.0, 0.0, 0.3, 0.6, 0.9])
        plotter.add(vol_pred)
        plotter.add(
            Text2D(
                f"{title_prefix}Prediction (t={step_idx})",
                pos="top-center",
                s=1.2,
                c="white",
                bg="darkblue",
                alpha=0.8,
            )
        )
        plotter.add(vedo.Axes(vol_pred, xtitle="X", ytitle="Y", ztitle="Z"))
        plotter.camera.SetPosition(cam_pos)
        plotter.camera.SetFocalPoint(focal_point)

        plotter.at(2)
        vol_diff = Volume(diff_mag)
        vol_diff.cmap("hot")
        vol_diff.alpha([0.0, 0.1, 0.4, 0.7, 1.0])
        plotter.add(vol_diff)
        plotter.add(
            Text2D(
                f"Difference — MSE: {mse:.6f}",
                pos="top-center",
                s=1.2,
                c="white",
                bg="darkred",
                alpha=0.8,
            )
        )
        plotter.add(vedo.Axes(vol_diff, xtitle="X", ytitle="Y", ztitle="Z"))
        plotter.camera.SetPosition(cam_pos)
        plotter.camera.SetFocalPoint(focal_point)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plotter.show()
        plotter.screenshot(save_path)
        plotter.close()
        return True
    except Exception as e:
        logger.warning(f"3D vedo render failed: {e}")
        return False


def _make_volume_cmap(name: str = "magma", n: int = 256):
    """Build a matplotlib ListedColormap with linearly increasing alpha.

    Samples ``n`` RGBA values and sets alpha = linspace(0, 1, n), avoiding
    vape4d.utils helpers, which do not support all matplotlib colormap types.
    """
    from matplotlib.colors import ListedColormap

    base = plt.get_cmap(name)
    rgba = base(np.linspace(0, 1, n)).copy()
    rgba[:, 3] = np.linspace(0, 1, n)
    return ListedColormap(rgba)


def _render_3d_volume_vape4d(
    ref_vol: np.ndarray,
    pred_vol: np.ndarray,
    step_idx: int,
    save_path: str,
    title_prefix: str = "",
    render_size: int = 512,
):
    """Render 3D volume comparison using vape4d (WebGPU ray-marching).

    Produces a side-by-side [Reference | Prediction | Difference] composite
    image with high-quality volume rendering via vape4d's ray-marching engine.

    Args:
        ref_vol: ``[D, H, W]`` reference scalar field.
        pred_vol: ``[D, H, W]`` prediction scalar field.
        step_idx: Time step for labelling.
        save_path: Output image path.
        title_prefix: Optional title prefix.
        render_size: Width/height of each individual render panel (default 512).
    """
    if not VAPE4D_AVAILABLE:
        return

    diff_vol = ref_vol - pred_vol
    mse = float(np.mean(diff_vol**2))

    try:
        ref_abs = np.abs(ref_vol).astype(np.float32)
        pred_abs = np.abs(pred_vol).astype(np.float32)
        diff_abs = np.abs(diff_vol).astype(np.float32)

        # Shared range for reference and prediction so colors are comparable.
        field_max = max(float(ref_abs.max()), float(pred_abs.max()), 1e-12)
        diff_max = max(float(diff_abs.max()), 1e-12)

        cmap_field = _make_volume_cmap("magma")
        cmap_diff = _make_volume_cmap("inferno")

        # vape4d expects [T, D, H, W].
        ref_4d = ref_abs[np.newaxis]
        pred_4d = pred_abs[np.newaxis]
        diff_4d = diff_abs[np.newaxis]

        camera = (0.6, 0.8)  # (polar, azimuthal) angles in radians

        img_ref = vape4d_render(
            ref_4d,
            cmap_field,
            time=0.0,
            width=render_size,
            height=render_size,
            vmin=0.0,
            vmax=field_max,
            background=(0, 0, 0, 1),
            distance_scale=3.0,
            camera_angle=camera,
        )  # [H, W, 4]

        img_pred = vape4d_render(
            pred_4d,
            cmap_field,
            time=0.0,
            width=render_size,
            height=render_size,
            vmin=0.0,
            vmax=field_max,
            background=(0, 0, 0, 1),
            distance_scale=3.0,
            camera_angle=camera,
        )  # [H, W, 4]

        img_diff = vape4d_render(
            diff_4d,
            cmap_diff,
            time=0.0,
            width=render_size,
            height=render_size,
            vmin=0.0,
            vmax=diff_max,
            background=(0, 0, 0, 1),
            distance_scale=3.0,
            camera_angle=camera,
        )  # [H, W, 4]

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        axes[0].imshow(img_ref)
        axes[0].set_title(
            f"{title_prefix}Reference (t={step_idx})", fontsize=13, color="white"
        )
        axes[0].axis("off")

        axes[1].imshow(img_pred)
        axes[1].set_title(
            f"{title_prefix}Prediction (t={step_idx})", fontsize=13, color="white"
        )
        axes[1].axis("off")

        axes[2].imshow(img_diff)
        axes[2].set_title(f"Difference — MSE: {mse:.6f}", fontsize=13, color="white")
        axes[2].axis("off")

        fig.patch.set_facecolor("black")
        fig.suptitle(
            f"{title_prefix}Step {step_idx} — 3D Volume Render (vape4d) — MSE: {mse:.6f}",
            fontsize=15,
            fontweight="bold",
            color="white",
        )
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="black")
        plt.close(fig)

    except Exception as e:
        logger.warning(f"3D vape4d render failed: {e}")
