#!/usr/bin/env python3
# ============================================================================
# scripts/export_weights.py
#
# Purpose:
#   Collect everything the container needs into docker/weights/ before building:
#     * nnU-Net result folders for every dataset/config (all folds, best-checkpoint
#       only by default) -> docker/weights/nnunet_results/,
#     * the tiny raw metadata (structures.json + dataset.json) per dataset
#       -> docker/weights/nnunet_raw/ (needed for post-proc + clinical metrics).
#   Reports total size and WARNS if > 15 GB (Docker Hub free tier ≈ 10 GB compressed).
#
# Inputs:   nnUNet_results + nnUNet_raw (from config.yaml) + the dataset list.
# Outputs:  docker/weights/{nnunet_results,nnunet_raw}/...
# Pipeline: milestone 7; run before scripts/build_docker.sh.
#
# Usage: python scripts/export_weights.py [--all-checkpoints] [--datasets ...]
# ============================================================================
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config, Config        # noqa: E402

DEFAULT_DATASETS = [
    "Dataset011_CINE_SAX", "Dataset012_CINE_2CH", "Dataset013_CINE_4CH",
    "Dataset021_LGE_SAX", "Dataset022_LGE_2CH", "Dataset023_LGE_4CH",
    "Dataset024_LGE_RAS", "Dataset025_LGE_SCAR_ROI",
]
# Files to skip when copying model folders to keep the image small.
SKIP_NAMES = {"checkpoint_latest.pth", "checkpoint_best.pth"}  # keep checkpoint_final.pth


def _dir_size_gb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / 1e9


def export(cfg: Config, datasets: List[str], all_checkpoints: bool, dest: Path) -> None:
    res_dst = dest / "nnunet_results"
    raw_dst = dest / "nnunet_raw"
    res_dst.mkdir(parents=True, exist_ok=True)
    raw_dst.mkdir(parents=True, exist_ok=True)

    for ds in datasets:
        src_res = cfg.nnunet_results / ds
        if src_res.is_dir():
            for f in src_res.rglob("*"):
                if f.is_dir():
                    continue
                if not all_checkpoints and f.name in SKIP_NAMES:
                    continue
                rel = f.relative_to(src_res)
                out = res_dst / ds / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out)
            print(f"[weights] {ds}: models exported")
        else:
            print(f"[weights] {ds}: NO trained model at {src_res} (skipped)")

        # Tiny raw metadata for post-proc + clinical.
        for meta in ("structures.json", "dataset.json"):
            mp = cfg.nnunet_raw / ds / meta
            if mp.exists():
                (raw_dst / ds).mkdir(parents=True, exist_ok=True)
                shutil.copy2(mp, raw_dst / ds / meta)

    size = _dir_size_gb(dest)
    print(f"\nTotal docker/weights size: {size:.2f} GB")
    if size > 15:
        print("WARNING: > 15 GB. Docker Hub free tier is ~10 GB compressed. "
              "Prune to best checkpoint only / fewer folds, or use a registry with more quota.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export trained weights into docker/weights/.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--all-checkpoints", action="store_true",
                    help="also copy best/latest checkpoints (default: final only)")
    ap.add_argument("--dest", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    dest = Path(args.dest) if args.dest else cfg.repo_root / "docker" / "weights"
    export(cfg, args.datasets, args.all_checkpoints, dest)


if __name__ == "__main__":
    main()
