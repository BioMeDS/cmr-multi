#!/usr/bin/env python3
# ============================================================================
# scripts/eval_scar_cascade.py
#
# Purpose:
#   Quantify the impact of the stage-2 scar cascade + intensity refinement on
#   the LGE SAX (Dataset021) validation cases of one fold. For each variant it
#   reports mean scar DSC and the scar-mass agreement (vPCC, RAE) the challenge
#   scores Task 2 on. Standalone & read-only w.r.t. training — safe to run while
#   other folds are still training (it only reads checkpoints + raw GT).
#
#   Variants:
#     stage1                 -> raw stage-1 scar (baseline; what you have now)
#     cascade                -> stage-1 + stage-2 scar model merged in
#     cascade+union          -> cascade scar  ∪  n-SD intensity scar in MYO
#     cascade+gated          -> n-SD intensity scar gated by a dilation of cascade scar
#
# Requires: stage-1 model (nnUNetTrainerCMRLGE) AND scar model
#           (nnUNetTrainerCMRScar, Dataset025) trained for the evaluated fold.
#
# Usage:
#   python scripts/eval_scar_cascade.py --fold 0 [--device cuda] [--no-tta]
# ============================================================================
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from common.config import load_config                          # noqa: E402
from common.io import load_label, load_volume, save_nifti, spacing_from_affine  # noqa: E402
from common.metrics import dice, pearson_cc, relative_absolute_error  # noqa: E402
from common.nnunet_predict import predict_folder               # noqa: E402
from common.postprocess_run import load_structures             # noqa: E402
from task2_lge.stage2_scar_cascade import predict_cascade      # noqa: E402
from task2_lge.intensity_postproc import refine_scar           # noqa: E402
from task2_lge.clinical_metrics import scar_mass_g, read_gt_scar_mass, _patient_id  # noqa: E402

STAGE1_DS = "Dataset021_LGE_SAX"
N_SD = 5.0
COMBINE_VARIANTS = {"cascade": "dl", "cascade+union": "union",
                    "cascade+gated": "dl_gated_by_intensity"}


def val_cases(cfg, dataset: str, fold: int) -> list[str]:
    splits = json.loads((cfg.nnunet_preprocessed / dataset / "splits_final.json").read_text())
    return list(splits[fold]["val"])


def scar_dice(pred_label: np.ndarray, gt_label: np.ndarray, scar_idx: int) -> float:
    return dice(pred_label == scar_idx, gt_label == scar_idx)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate the LGE scar cascade on a fold's val set.")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--scar-trainer", default="nnUNetTrainerCMRScar",
                    help="scar-stage trainer to evaluate (for A/B testing variants)")
    ap.add_argument("--gpu", type=int, default=None,
                    help="CUDA device index to pin (respected by the internal predictors)")
    args = ap.parse_args()

    if args.gpu is not None:                 # pin BEFORE any predictor initialises CUDA
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    cfg = load_config(args.config)
    fold = args.fold
    tta = not args.no_tta
    structures = load_structures(cfg, STAGE1_DS)        # {0:bg,1:LV,2:MYO,3:SCAR,4:RV}
    name_to_idx = {v: k for k, v in structures.items()}
    scar_idx, myo_idx = name_to_idx["SCAR"], name_to_idx["MYO"]

    raw = cfg.nnunet_raw / STAGE1_DS
    cases = val_cases(cfg, STAGE1_DS, fold)
    gt_mass = read_gt_scar_mass(cfg)
    print(f"[eval] fold {fold}: {len(cases)} val cases -> {cases}")

    work = REPO / "logs" / "eval_scar" / f"fold{fold}"
    in_dir, s1_dir = work / "in", work / "stage1"
    for d in (in_dir, s1_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ---- stage-1 prediction on the val images (single-fold model) ----------
    for c in cases:
        src = raw / "imagesTr" / f"{c}_0000.nii.gz"
        (in_dir / src.name).write_bytes(src.read_bytes())
    predict_folder(cfg, STAGE1_DS, in_dir, s1_dir, trainer="nnUNetTrainerCMRLGE",
                   folds=(fold,), tta=tta, device=args.device, configuration="3d_fullres")

    # ---- per-case labels for each variant ----------------------------------
    # results[variant][case] = label array (network indices)
    results: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("stage1", *COMBINE_VARIANTS)}
    for c in cases:
        img = load_volume(raw / "imagesTr" / f"{c}_0000.nii.gz", dtype=np.float32).data
        s1_path = s1_dir / f"{c}.nii.gz"
        results["stage1"][c] = load_label(s1_path).data

        merged = predict_cascade(cfg, raw / "imagesTr" / f"{c}_0000.nii.gz", s1_path,
                                 work / "cascade" / f"{c}.nii.gz", trainer=args.scar_trainer,
                                 folds=(fold,), tta=tta, device=args.device)
        for variant, mode in COMBINE_VARIANTS.items():
            results[variant][c] = refine_scar(img, merged, structures,
                                              method="nsd", n_sd=N_SD, combine=mode)

    # ---- score every variant: mean scar DSC + scar-mass vPCC/RAE -----------
    print(f"\n{'variant':<16}{'scar DSC':>10}{'vPCC':>10}{'RAE':>10}")
    print("-" * 46)
    summary = {}
    for variant, by_case in results.items():
        dscs, pred_m, gt_m = [], [], []
        for c in cases:
            lab = by_case[c]
            gt = load_label(raw / "labelsTr" / f"{c}.nii.gz").data
            dscs.append(scar_dice(lab, gt, scar_idx))
            pid = _patient_id(c)
            if pid in gt_mass:
                sp = spacing_from_affine(load_label(raw / "labelsTr" / f"{c}.nii.gz").affine, 3)
                pred_m.append(scar_mass_g(lab, scar_idx, sp))
                gt_m.append(gt_mass[pid])
        vpcc = pearson_cc(pred_m, gt_m) if len(pred_m) > 1 else float("nan")
        rae = relative_absolute_error(pred_m, gt_m) if pred_m else float("nan")
        mean_dsc = float(np.mean(dscs))
        summary[variant] = {"scar_dsc": mean_dsc, "vPCC": vpcc, "RAE": rae}
        print(f"{variant:<16}{mean_dsc:>10.4f}{vpcc:>10.4f}{rae:>10.4f}")

    out = work / "summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\n[eval] wrote {out}")


if __name__ == "__main__":
    main()
