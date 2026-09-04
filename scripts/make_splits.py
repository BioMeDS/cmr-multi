#!/usr/bin/env python3
# ============================================================================
# scripts/make_splits.py
#
# Purpose:
#   Generate nnU-Net `splits_final.json` for one or more datasets using the
#   patient-grouped 5-fold from common/splits.py, so multiple cases from one
#   patient (CINE phases/frames) never leak across train/val. Reads the
#   case_to_patient.json written by conversion.
#
# Inputs:   nnUNet_raw/<Dataset>/case_to_patient.json + config.yaml.
# Outputs:  nnUNet_preprocessed/<Dataset>/splits_final.json.
# Pipeline: run AFTER preprocessing (the preprocessed dir must exist) and before
#           training, OR pre-create the dir. Safe to run after planning.
#
# Usage: python scripts/make_splits.py --datasets Dataset011_CINE_SAX ...
# ============================================================================
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config           # noqa: E402
from common.splits import make_nnunet_splits, write_splits   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Write patient-grouped nnU-Net splits.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="+", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    n_folds = int(cfg.get("evaluation", "n_folds", default=5))
    seed = int(cfg.get("evaluation", "seed", default=42))

    for ds in args.datasets:
        c2p_path = cfg.nnunet_raw / ds / "case_to_patient.json"
        if not c2p_path.exists():
            print(f"[skip] {ds}: {c2p_path} missing (convert first)")
            continue
        case_to_patient = json.loads(c2p_path.read_text())
        splits = make_nnunet_splits(case_to_patient, n_folds=n_folds, seed=seed)
        out = cfg.nnunet_preprocessed / ds / "splits_final.json"
        write_splits(splits, out)
        print(f"[ok] {ds}: wrote {out}  ({n_folds} folds, "
              f"{len(case_to_patient)} cases, {len(set(case_to_patient.values()))} patients)")


if __name__ == "__main__":
    main()
