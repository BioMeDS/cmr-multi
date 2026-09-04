#!/usr/bin/env python3
# ============================================================================
# task1_cine/convert_to_nnunet.py
#
# Purpose:
#   Build the Task-1 (Cine) nnU-Net raw datasets:
#     Dataset011_CINE_SAX (3D, per-phase stacks; 2d_frames fallback via config),
#     Dataset012_CINE_2CH (2d config), Dataset013_CINE_4CH (2d config).
#   All CINE datasets go through the slice x phase decode (common/nnunet_convert).
#
# Inputs:   config.yaml + the on-disk CINE data.
# Outputs:  nnUNet_raw/<Dataset01x_*>/ (+ structures.json, case_to_patient.json).
# Pipeline: milestone 2. Run after data is linked (`make data`).
#
# Usage:
#   python task1_cine/convert_to_nnunet.py [--datasets D011 ...] [--limit N]
# ============================================================================
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config, export_nnunet_env   # noqa: E402
from common.nnunet_convert import convert_dataset           # noqa: E402

CINE_DATASETS = ["Dataset011_CINE_SAX", "Dataset012_CINE_2CH", "Dataset013_CINE_4CH"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert CINE views to nnU-Net raw datasets.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=CINE_DATASETS,
                    help="subset of CINE datasets to convert")
    ap.add_argument("--limit", type=int, default=None, help="max patients (smoke test)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    export_nnunet_env(cfg)
    for ds in args.datasets:
        convert_dataset(cfg, ds, limit=args.limit)


if __name__ == "__main__":
    main()
