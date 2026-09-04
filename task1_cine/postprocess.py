#!/usr/bin/env python3
# ============================================================================
# task1_cine/postprocess.py
#
# Purpose:
#   Anatomical post-processing rules for the Cine views, composed from
#   common/postprocess_anatomy primitives. Rules use CANONICAL structure names
#   so they are independent of network indices.
#
#   Rationale:
#     * largest-CC + hole-fill for the compact ventricle/myocardium structures,
#     * LV cavity must sit inside MYO (topology),
#     * remove RV / atria fragments far from the ventricular mass.
#
# Usage: python task1_cine/postprocess.py --dataset Dataset011_CINE_SAX \
#          --in <pred_dir> --out <out_dir>
# ============================================================================
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config                 # noqa: E402
from common.postprocess_run import postprocess_folder  # noqa: E402

# Per-dataset rule sets (canonical names). Tune as ablations dictate.
RULES = {
    "Dataset011_CINE_SAX": [
        {"op": "largest_cc", "classes": ["LV", "MYO", "RV"]},
        # Drop clearly-spurious basal/apical partial slices (a tiny end slice with a
        # big drop vs its neighbour). These inflate HD by ~one slice thickness
        # (~8mm on SAX) while barely touching Dice/ASD. Conservative thresholds:
        # only truly tiny end slices are removed, so legitimate apical taper stays.
        {"op": "trim_end_slices", "classes": ["LV", "MYO", "RV"], "area_ratio": 0.10, "max_abs": 40},
        {"op": "fill_holes", "classes": ["LV", "MYO"], "mode": "2d"},
        {"op": "inside", "inner": "LV", "outer": "MYO"},
        {"op": "remove_far", "targets": ["RV"], "reference": ["LV", "MYO"], "max_dist": 25.0},
    ],
    "Dataset012_CINE_2CH": [
        {"op": "largest_cc", "classes": ["LV", "MYO"]},
        {"op": "fill_holes", "classes": ["LV", "MYO"], "mode": "2d"},
    ],
    "Dataset013_CINE_4CH": [
        {"op": "largest_cc", "classes": ["LV", "MYO", "RV", "LA", "RA"]},
        {"op": "fill_holes", "classes": ["LV", "MYO"], "mode": "2d"},
        {"op": "remove_far", "targets": ["LA", "RA"], "reference": ["LV", "MYO", "RV"],
         "max_dist": 30.0},
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Cine anatomical post-processing.")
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
