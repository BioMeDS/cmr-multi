#!/usr/bin/env python3
# ============================================================================
# task2_lge/convert_to_nnunet.py
#
# Purpose:
#   Build the Task-2 (LGE) nnU-Net raw datasets:
#     Dataset021_LGE_SAX (3D), Dataset022_LGE_2CH (2d), Dataset023_LGE_4CH (2d),
#     Dataset024_LGE_RAS (3D; structure = LA, source LASC2018 — see D1).
#   LGE data is well-formed 3D / thin stacks -> plain pass-through with label
#   harmonization (SCAR may be absent in a case; that is valid).
#
# Inputs:   config.yaml + the on-disk LGE data.
# Outputs:  nnUNet_raw/<Dataset02x_*>/ (+ structures.json, case_to_patient.json).
# Pipeline: milestone 2.
#
# Usage:
#   python task2_lge/convert_to_nnunet.py [--datasets D021 ...] [--limit N]
# ============================================================================
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config, export_nnunet_env   # noqa: E402
from common.nnunet_convert import convert_dataset           # noqa: E402

LGE_DATASETS = ["Dataset021_LGE_SAX", "Dataset022_LGE_2CH",
                "Dataset023_LGE_4CH", "Dataset024_LGE_RAS"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert LGE views to nnU-Net raw datasets.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="*", default=LGE_DATASETS)
    ap.add_argument("--limit", type=int, default=None, help="max patients (smoke test)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    export_nnunet_env(cfg)
    for ds in args.datasets:
        convert_dataset(cfg, ds, limit=args.limit)


if __name__ == "__main__":
    main()
