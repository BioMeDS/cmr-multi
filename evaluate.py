#!/usr/bin/env python3
# ============================================================================
# evaluate.py
#
# Purpose:
#   Official-metric evaluation (spec §8) for a folder of predicted segmentations
#   vs ground truth, for one nnU-Net dataset. Produces:
#     * results_per_patient.csv — one row per case: DSC/HD/ASD per structure
#       (+ scar mass for LGE SAX),
#     * results_summary.csv     — one row: mean per-structure + overall, and
#       PCC (Task 1, deferred) / vPCC + RAE (Task 2).
#   Prints the summary as a readable table.
#
#   Distance metrics (HD/ASD) are official for Task 1 only; for Task 2 we report
#   DSC (and compute HD/ASD only with --distances for diagnostics).
#
# Inputs:   --dataset, --pred <dir>, [--gt <dir>=raw labelsTr], --out <dir>.
# Outputs:  the two CSVs + stdout table.
# Pipeline: milestone 6; final stage of both tasks.
#
# Usage:
#   python evaluate.py --dataset Dataset021_LGE_SAX --pred <pred_dir> --out <out>
# ============================================================================
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import load_config, Config                       # noqa: E402
from common.io import load_label, spacing_from_affine               # noqa: E402
from common.metrics import (evaluate_label_pair, aggregate_structure_metrics)  # noqa: E402
from common.postprocess_run import load_structures                  # noqa: E402


def _task_of(dataset: str) -> str:
    return "cine" if "CINE" in dataset else "lge"


def _match_pairs(pred_dir: Path, gt_dir: Path) -> List[tuple]:
    preds = {p.name: p for p in pred_dir.glob("*.nii.gz")}
    pairs = []
    for name, pp in sorted(preds.items()):
        gp = gt_dir / name
        if gp.exists():
            pairs.append((name.replace(".nii.gz", ""), pp, gp))
    return pairs


def evaluate_dataset(cfg: Config, dataset: str, pred_dir: Path, gt_dir: Optional[Path],
                     out_dir: Path, compute_distances: Optional[bool] = None) -> Dict:
    task = _task_of(dataset)
    if compute_distances is None:
        compute_distances = (task == "cine")        # official: HD/ASD are Task-1 only
    structures = load_structures(cfg, dataset)
    penalty = float(cfg.get("evaluation", "hd_penalty_mm", default=373.0))
    gt_dir = gt_dir or (cfg.nnunet_raw / dataset / "labelsTr")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = _match_pairs(Path(pred_dir), Path(gt_dir))
    if not pairs:
        raise FileNotFoundError(f"no matching pred/GT pairs in {pred_dir} vs {gt_dir}")

    per_case: List[Dict] = []
    rows: List[Dict] = []
    for case, pp, gp in pairs:
        pred = load_label(pp)
        gt = load_label(gp)
        spacing = spacing_from_affine(gt.affine, n_spatial=min(3, gt.data.ndim))
        m = evaluate_label_pair(pred.data, gt.data, structures, spacing,
                                hd_penalty_mm=penalty, compute_distances=compute_distances)
        per_case.append(m)
        row = {"case": case}
        for name, sm in m.items():
            row[f"dice_{name}"] = sm.dice
            if compute_distances:
                row[f"hd_{name}"] = sm.hd
                row[f"asd_{name}"] = sm.asd
                row[f"hd95_{name}"] = sm.hd95
        row["dice_mean_fg"] = float(np.mean([sm.dice for sm in m.values()]))
        rows.append(row)

    per_patient = pd.DataFrame(rows)
    summary = aggregate_structure_metrics(per_case)

    # Task-2 clinical: scar mass vPCC + RAE on LGE SAX.
    clinical: Dict[str, float] = {}
    if dataset == "Dataset021_LGE_SAX":
        from task2_lge.clinical_metrics import evaluate_scar_mass
        sc = evaluate_scar_mass(cfg, Path(pred_dir), dataset)
        clinical = {"vPCC_scar_mass": sc["vPCC"], "RAE_scar_mass": sc["RAE"]}
        # Scar mass per patient is written to its own CSV (kept separate from the
        # per-structure segmentation table).
        sc["per_patient"].to_csv(out_dir / "results_scar_mass_per_patient.csv", index=False)

    # Write outputs.
    per_patient.to_csv(out_dir / "results_per_patient.csv", index=False)
    summary_row = {"dataset": dataset, "n_cases": len(pairs)}
    for name, vals in summary.items():
        for k, v in vals.items():
            summary_row[f"{k}_{name}"] = v
    summary_row.update(clinical)
    pd.DataFrame([summary_row]).to_csv(out_dir / "results_summary.csv", index=False)

    _print_summary(dataset, summary, clinical, compute_distances)
    return {"summary": summary, "clinical": clinical, "per_patient": per_patient}


def _print_summary(dataset: str, summary: Dict, clinical: Dict, distances: bool) -> None:
    try:
        from tabulate import tabulate
    except Exception:  # noqa: BLE001
        tabulate = None
    cols = ["structure", "DSC"] + (["HD(mm)", "ASD(mm)", "HD95(mm)"] if distances else [])
    table = []
    for name, vals in summary.items():
        r = [name, f"{vals['dice']:.4f}"]
        if distances:
            r += [f"{vals['hd']:.2f}", f"{vals['asd']:.2f}", f"{vals['hd95']:.2f}"]
        table.append(r)
    print(f"\n=== {dataset} — segmentation summary ===")
    print(tabulate(table, headers=cols, tablefmt="github") if tabulate
          else "\n".join("  ".join(map(str, r)) for r in [cols] + table))
    if clinical:
        print("\nclinical:", "  ".join(f"{k}={v:.4f}" for k, v in clinical.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description="CMR-MULTI official-metric evaluation.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", default=None, help="GT labels dir (default: raw labelsTr)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--distances", action="store_true", help="force HD/ASD (else task default)")
    ap.add_argument("--no-distances", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cd = True if args.distances else (False if args.no_distances else None)
    evaluate_dataset(cfg, args.dataset, Path(args.pred),
                     Path(args.gt) if args.gt else None, Path(args.out), compute_distances=cd)


if __name__ == "__main__":
    main()
