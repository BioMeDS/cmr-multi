#!/usr/bin/env python3
# ============================================================================
# task2_lge/postprocess.py
#
# Purpose:
#   Anatomical post-processing for the LGE views. Same ventricle/myocardium
#   cleanup as Cine, PLUS scar topology: SCAR must lie inside MYO (a small
#   dilation tolerates boundary voxels). SCAR connected components are NOT
#   dropped by largest-CC (scar is legitimately multi-focal/sparse).
#
# Usage: python task2_lge/postprocess.py --dataset Dataset021_LGE_SAX \
#          --in <pred_dir> --out <out_dir>
# ============================================================================
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config                 # noqa: E402
from common.postprocess_run import postprocess_folder  # noqa: E402

RULES = {
    "Dataset021_LGE_SAX": [
        {"op": "largest_cc", "classes": ["LV", "MYO", "RV"]},   # NOT SCAR
        {"op": "fill_holes", "classes": ["LV", "MYO"], "mode": "2d"},
        {"op": "inside", "inner": "LV", "outer": "MYO"},
        {"op": "confine", "class": "SCAR", "within": "MYO", "dilation": 2},
        {"op": "remove_far", "targets": ["RV"], "reference": ["LV", "MYO"], "max_dist": 25.0},
    ],
    "Dataset022_LGE_2CH": [
        {"op": "largest_cc", "classes": ["LV", "MYO"]},
        {"op": "fill_holes", "classes": ["LV", "MYO"], "mode": "2d"},
        {"op": "confine", "class": "SCAR", "within": "MYO", "dilation": 2},
    ],
    "Dataset023_LGE_4CH": [
        {"op": "largest_cc", "classes": ["LV", "MYO", "RV"]},
        {"op": "fill_holes", "classes": ["LV", "MYO"], "mode": "2d"},
        {"op": "confine", "class": "SCAR", "within": "MYO", "dilation": 2},
    ],
    "Dataset024_LGE_RAS": [
        {"op": "largest_cc", "classes": ["LA"]},                # single atrial blood pool
        {"op": "fill_holes", "classes": ["LA"], "mode": "2d"},
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="LGE anatomical post-processing.")
    ap.add_argument("--dataset", required=True, choices=list(RULES))
    ap.add_argument("--in", dest="in_dir", required=True)
    ap.add_argument("--out", dest="out_dir", required=True)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    postprocess_folder(cfg, args.dataset, Path(args.in_dir), Path(args.out_dir),
                       RULES[args.dataset])


if __name__ == "__main__":
    main()
