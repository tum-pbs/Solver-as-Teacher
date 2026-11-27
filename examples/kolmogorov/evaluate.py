"""Score a trained example run on held-out test trajectories.

Loads the validation-selected checkpoint (``best_model.pt``) of the run described by
CONFIG, rolls the student out autoregressively in float32 from the first frame of the
first five test trajectories, and reports the RMSE over all predicted steps and channels.
This is the protocol behind the expected results in this directory's README.

    python examples/kolmogorov/evaluate.py examples/kolmogorov/kf3d_sat0.yaml
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="Example YAML used for training")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="The same overrides passed to sat-train, so the run is found",
    )
    parser.add_argument(
        "--checkpoint",
        help="Model file to score (default: best_model.pt of the configured run)",
    )
    parser.add_argument(
        "--data",
        help="Test trajectories (default: the validation path with _val.npy -> _test.npy)",
    )
    parser.add_argument("--trajectories", type=int, default=5)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--device", help="Default: cuda when available, else cpu")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()

    import numpy as np
    import torch
    import yaml
    from solver_teacher.models import build_model
    from solver_teacher.trainer import SaTConfig

    # A given checkpoint is all the student needs: skip the warm-up and the pretrained
    # weights that training starts from, so the released weights can be scored alone.
    scoring = {"warmup_phase": None, "resume": False, "phase": "sft"}
    if args.checkpoint:
        raw = yaml.safe_load(args.config.read_text())
        SaTConfig.apply_set_overrides(raw, args.set)
        raw.update(scoring, model_checkpoint=args.checkpoint)
        config = SaTConfig.from_dict(raw)
    else:
        config = SaTConfig.from_yaml(str(args.config), set_overrides=args.set)
    checkpoint = Path(args.checkpoint or config.get_run_manager().best_model_path())
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"No checkpoint at {checkpoint}; train first with "
            f"`sat-train --config {args.config}` or pass --checkpoint"
        )
    data_path = args.data
    if data_path is None:
        if not config.eval_data_path.endswith("_val.npy"):
            raise ValueError("Cannot derive the test path; pass --data")
        data_path = config.eval_data_path[: -len("_val.npy")] + "_test.npy"
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    # Same student as training, loaded from the selected checkpoint without warm-up.
    eval_config = SaTConfig.from_dict(
        {
            **config.to_dict(),
            "model_checkpoint": str(checkpoint),
            **scoring,
        }
    )
    model = build_model(eval_config).to(device).eval()

    raw = np.load(data_path, mmap_mode="r")[: args.trajectories, : args.steps + 1]
    if raw.shape[:2] != (args.trajectories, args.steps + 1):
        raise ValueError(f"{data_path} is too short for this protocol: {raw.shape}")
    data = torch.from_numpy(np.array(raw)).float()
    if data.shape[2] < config.pad_channels:
        shape = list(data.shape)
        shape[2] = config.pad_channels - data.shape[2]
        data = torch.cat([data, torch.zeros(shape)], dim=2)

    with torch.no_grad():
        state = data[:, 0].to(device)
        frames = []
        for step in range(args.steps):
            state = model(state)
            if not torch.isfinite(state).all():
                raise RuntimeError(f"Non-finite prediction at step {step + 1}")
            frames.append(state.cpu())
    prediction = torch.stack(frames, dim=1)
    target = data[:, 1 : args.steps + 1]
    squared = (prediction - target) ** 2
    report = {
        "config": str(args.config),
        "checkpoint": str(checkpoint),
        "test_data": str(data_path),
        "trajectories": args.trajectories,
        "steps": args.steps,
        "horizon_rmse": {
            str(h): float(squared[:, :h].mean().sqrt())
            for h in (10, 30, args.steps)
            if h <= args.steps
        },
        "rmse_per_step": [
            float(v) for v in squared.mean(dim=(0, 2, *range(3, squared.dim()))).sqrt()
        ],
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {k: report[k] for k in ("checkpoint", "test_data", "horizon_rmse")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
