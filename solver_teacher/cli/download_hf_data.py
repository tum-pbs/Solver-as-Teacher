"""Download the 3D Kolmogorov-flow (KF3D) trajectories (train/validation/test splits)."""

import argparse
import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)
REPO_ID = "thuerey-group/Solver-as-Teacher"
SPLITS = ("train", "val", "test")
SUBSETS = {
    "kf3d": {
        "hf_dir": "KF3D/data",
        "local_prefix": "3d_phy_kolm_flow_3d__kolm3d_64_re100",
        "description": "KF3D, 3D Kolmogorov flow in velocity formulation (Re≈100, 64³)",
    },
}


def _download_file(
    hf_dir: str,
    remote_relative: Path,
    output_dir: Path,
    force: bool,
    local_relative: Path | None = None,
) -> None:
    """Download one repository-relative file to a (possibly renamed) local path."""
    from huggingface_hub import hf_hub_download

    local_path = output_dir / (
        local_relative if local_relative is not None else remote_relative
    )
    if local_path.exists() and not force:
        logger.info(
            "  Skipping %s (already exists; use --force to overwrite)", local_path.name
        )
        return

    remote_name = f"{hf_dir}/{remote_relative.as_posix()}"
    logger.info("  Downloading %s -> %s", remote_name, local_path)
    try:
        downloaded = hf_hub_download(
            repo_id=REPO_ID,
            filename=remote_name,
            repo_type="dataset",
            force_download=force,
        )
    except Exception as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code == 401:
            raise PermissionError(
                f"Hugging Face rejected the request for {remote_name!r} in {REPO_ID!r}. "
                "The dataset is public, so the usual cause is an invalid stored token: "
                "run `hf auth logout` or unset HF_TOKEN and try again."
            ) from exc
        raise
    local_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(downloaded, local_path)
    logger.info("    Saved to %s", local_path)


def download_subset(name, output_dir, force=False, splits=SPLITS):
    info = SUBSETS[name]
    output_dir = Path(output_dir)
    prefix = info["local_prefix"]
    # Validation trajectories select the best checkpoint; test trajectories
    # are only used for the final score.
    for remote, local in [
        *((f"{split}.npy", f"{prefix}_{split}.npy") for split in splits),
        ("metadata.json", prefix + ".json"),
    ]:
        _download_file(info["hf_dir"], Path(remote), output_dir, force, Path(local))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subsets", nargs="+", choices=list(SUBSETS), default=list(SUBSETS)
    )
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination directory (default: Dataset/apebench-scraped/data)",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        for name, info in SUBSETS.items():
            print(f"{name}: {info['description']}")
        return
    logging.basicConfig(level=logging.INFO)
    destination = args.output or Path("Dataset") / "apebench-scraped" / "data"
    for name in args.subsets:
        download_subset(name, destination, args.force, args.splits)


if __name__ == "__main__":
    main()
