"""Evaluate a saved SaT student on reference trajectories."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="config.yaml saved with a training run",
    )
    parser.add_argument(
        "--checkpoint", required=True, help="checkpoint-N directory or saved model"
    )
    parser.add_argument("--data", help="Override evaluation trajectory path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("metrics.json"))
    args = parser.parse_args()
    import torch
    from solver_teacher.trainer import SaTConfig
    from solver_teacher.models import build_model
    from solver_teacher.data import load_eval_tensor
    from solver_teacher.evaluation import EvaluationEngine

    config = SaTConfig.from_yaml(
        str(args.config),
        overrides={
            "model_checkpoint": args.checkpoint,
            "resume": False,
            "warmup_phase": None,
            "phase": "sft",
        },
    )
    model = build_model(config)
    if config.peft_strategy == "lora":
        from peft import PeftModel

        adapter = Path(args.checkpoint)
        if (adapter / "adapter_config.json").exists():
            model = PeftModel.from_pretrained(model, str(adapter))
            extra = adapter / "extra_trainable.safetensors"
            if extra.is_file():
                from safetensors.torch import load_file

                model.load_state_dict(load_file(str(extra)), strict=False)
    model = model.to(args.device)
    data = load_eval_tensor(args.data or config.eval_data_path)
    if data.shape[2] < config.pad_channels:
        shape = list(data.shape)
        shape[2] = config.pad_channels - data.shape[2]
        data = torch.cat([data, data.new_zeros(shape)], dim=2)
    metrics = EvaluationEngine(
        config.eval_horizons,
        config.eval_metrics,
        channel_weights=config.loss_channel_weights,
    ).evaluate(model, data, device=torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
