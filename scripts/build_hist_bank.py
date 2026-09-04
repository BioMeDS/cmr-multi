#!/usr/bin/env python3
# ============================================================================
# scripts/build_hist_bank.py
#
# Purpose:
#   Build per-dataset histogram-matching reference banks for the
#   HistogramMatchingTransform. Samples reference intensity distributions from
#   each dataset's converted training images and writes <dataset>.npz into the
#   configured bank_dir. Trainers auto-load the bank if present (else no-op).
#
# Inputs:   nnUNet_raw/<Dataset>/imagesTr/*.nii.gz + config.yaml.
# Outputs:  <augmentation.histogram_matching.bank_dir>/<Dataset>.npz.
# Pipeline: run after conversion, before training (optional but recommended).
#
# Usage: python scripts/build_hist_bank.py --datasets Dataset021_LGE_SAX ...
# ============================================================================
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config                              # noqa: E402
from augmentation.histogram_matching import build_reference_bank   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Build histogram-matching reference banks.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--n-refs", type=int, default=20, help="reference images per dataset")
    ap.add_argument("--n-samples", type=int, default=4096)
    args = ap.parse_args()

    cfg = load_config(args.config)
    bank_dir = cfg.get("augmentation", "histogram_matching", "bank_dir",
                       default="../nnunet/hist_banks")
    out_dir = cfg._resolve(bank_dir)
    for ds in args.datasets:
        imgs = sorted((cfg.nnunet_raw / ds / "imagesTr").glob("*_0000.nii.gz"))[: args.n_refs]
        if not imgs:
            print(f"[skip] {ds}: no images (convert first)")
            continue
        out = build_reference_bank(imgs, out_dir / f"{ds}.npz", n_samples=args.n_samples,
                                   seed=int(cfg.get("evaluation", "seed", default=42)))
        print(f"[ok] {ds}: {len(imgs)} refs -> {out}")


if __name__ == "__main__":
    main()
