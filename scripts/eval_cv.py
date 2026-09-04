#!/usr/bin/env python3
# ============================================================================
# scripts/eval_cv.py
#
# Purpose:
#   Honest five-fold cross-validation evaluation for a segmentation dataset.
#   Unlike predicting imagesTr with the full ensemble (which scores each case
#   with folds that trained on it, inflating the metrics), this predicts every
#   fold's *held-out* validation cases with that fold's single model, assembles
#   one prediction per case, post-processes, and scores against the raw GT.
#
#   This mirrors the per-fold protocol in scripts/eval_scar_cascade.py and is
#   the number you can defensibly report as cross-validation.
#
# Outputs (under logs/eval_cv/<dataset>/):
#   raw/   single-fold held-out predictions assembled across folds
#   pp/    anatomy post-processed predictions (if the dataset has RULES)
#   results_per_patient.csv, results_summary.csv (the evaluate.py outputs)
#
# Usage:
#   python scripts/eval_cv.py --dataset Dataset021_LGE_SAX [--no-tta] [--folds 0 1 2 3 4]
# ============================================================================
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from common.config import load_config                          # noqa: E402
from common.nnunet_predict import predict_folder               # noqa: E402
from common.postprocess_run import postprocess_folder          # noqa: E402
from evaluate import evaluate_dataset                          # noqa: E402


def trainer_for(dataset: str) -> str:
    return "nnUNetTrainerCMR" if "CINE" in dataset else "nnUNetTrainerCMRLGE"


def rules_for(dataset: str):
    from task1_cine.postprocess import RULES as R1
    from task2_lge.postprocess import RULES as R2
    return {**R1, **R2}.get(dataset)


def val_cases(cfg, dataset: str, fold: int) -> list[str]:
    splits = json.loads((cfg.nnunet_preprocessed / dataset / "splits_final.json").read_text())
    return list(splits[fold]["val"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Honest per-fold CV evaluation for one dataset.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--trainer", default=None, help="default: CMR for Cine, CMRLGE for LGE")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ds = args.dataset
    trainer = args.trainer or trainer_for(ds)
    raw = cfg.nnunet_raw / ds

    work = REPO / "logs" / "eval_cv" / ds
    raw_out = work / "raw"
    raw_out.mkdir(parents=True, exist_ok=True)

    # ---- per-fold prediction on each fold's held-out val cases -------------
    for fold in args.folds:
        cases = val_cases(cfg, ds, fold)
        print(f"[cv] {ds} fold {fold}: {len(cases)} held-out cases")
        in_dir = work / "in" / f"fold{fold}"
        in_dir.mkdir(parents=True, exist_ok=True)
        pending = []
        for c in cases:
            if (raw_out / f"{c}.nii.gz").exists():        # resume: already predicted
                continue
            src = raw / "imagesTr" / f"{c}_0000.nii.gz"
            (in_dir / src.name).write_bytes(src.read_bytes())
            pending.append(c)
        if not pending:
            print(f"[cv]   fold {fold} already done, skipping prediction")
            continue
        fold_out = work / "byfold" / f"fold{fold}"
        predict_folder(cfg, ds, in_dir, fold_out, trainer=trainer,
                       folds=(fold,), tta=not args.no_tta, device=args.device)
        for c in pending:                                  # assemble into one dir
            (raw_out / f"{c}.nii.gz").write_bytes((fold_out / f"{c}.nii.gz").read_bytes())

    # ---- post-process the assembled held-out predictions -------------------
    rules = rules_for(ds)
    pred_dir = raw_out
    if rules:
        pp_out = work / "pp"
        postprocess_folder(cfg, ds, raw_out, pp_out, rules)
        pred_dir = pp_out

    # ---- score against raw GT ----------------------------------------------
    evaluate_dataset(cfg, ds, pred_dir, None, work)
    print(f"\n[cv] wrote results to {work}/results_summary.csv")


if __name__ == "__main__":
    main()
