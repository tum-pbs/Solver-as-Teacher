"""Download the pretrained P3D student or the released SaT-0 weights."""

import argparse
import shutil
from pathlib import Path

PROJECT_ROOT = Path.cwd()
P3D_REPO_ID = "thuerey-group/p3d"
P3D_SIZES = {"S": {"filename": "P3D_S_ape3d_crop128.ckpt", "dir": "P3D-S"}}
MODEL_DEFAULTS = {"p3d": ["S"]}
RELEASED_REPO_ID = "thuerey-group/Solver-as-Teacher"
RELEASED = {"kf3d-sat0": "KF3D/weights/p3d_s_kf3d_sat0.pt"}


def download_p3d(sizes: list[str]):
    """Download P3D weights from HuggingFace."""
    from huggingface_hub import hf_hub_download

    root = PROJECT_ROOT / "Weights" / "pretrained" / "p3d"
    for size in sizes:
        cfg = P3D_SIZES.get(size)
        if cfg is None:
            print(f"  Unknown P3D size '{size}'. Available: {list(P3D_SIZES.keys())}")
            continue
        dest_dir = root / cfg["dir"]
        dest_file = dest_dir / cfg["filename"]
        if dest_file.exists():
            print(f"  [P3D-{size}] Already exists: {dest_file}")
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [P3D-{size}] Downloading {cfg['filename']} → {dest_dir}/")
        hf_hub_download(
            repo_id=P3D_REPO_ID,
            filename=cfg["filename"],
            local_dir=str(dest_dir),
        )
        print(f"  [P3D-{size}] Done: {dest_file}")


def download_released(name: str) -> Path:
    """Download post-trained weights to ``Weights/released/``."""
    from huggingface_hub import hf_hub_download

    dest_dir = PROJECT_ROOT / "Weights" / "released"
    dest_file = dest_dir / Path(RELEASED[name]).name
    if dest_file.exists():
        print(f"  [{name}] Already exists: {dest_file}")
        return dest_file
    print(f"  [{name}] Downloading {RELEASED[name]} → {dest_dir}/")
    # Data and weights share one dataset repository.
    downloaded = hf_hub_download(
        repo_id=RELEASED_REPO_ID, filename=RELEASED[name], repo_type="dataset"
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(downloaded, dest_file)
    print(f"  [{name}] Done: {dest_file}")
    return dest_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[*MODEL_DEFAULTS, *RELEASED])
    parser.add_argument(
        "--size",
        nargs="+",
        help="Size of the pretrained model (only the released size is available)",
    )
    args = parser.parse_args()
    if args.model in RELEASED:
        if args.size:
            parser.error(f"{args.model} has no --size")
        download_released(args.model)
        return
    sizes = args.size or MODEL_DEFAULTS[args.model]
    if sizes != MODEL_DEFAULTS[args.model]:
        parser.error(
            f"This release uses {args.model} size {MODEL_DEFAULTS[args.model]}"
        )
    download_p3d(sizes)


if __name__ == "__main__":
    main()
