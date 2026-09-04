"""Evaluate predicted masks against ground truth.

Matches prediction and GT files by name, routes each to its sub-problem to know
the label map, computes Dice/HD95/ASSD, and writes a report CSV + console table.

Usage:
    python scripts/05_evaluate.py --config configs/default.yaml \
        --predictions_dir X:/outputs/val_preds --ground_truth_dir X:/data/val_gt

Optionally supply per-patient clinical values to include the challenge clinical
terms (EF PCC, scar-mass vPCC/RAE) and get the exact Overall Score. Each CSV has
columns ``patient,pred,gt``:
    ... --ef_csv X:/outputs/ef.csv --mass_csv X:/outputs/scar_mass.csv
Without them, only the segmentation terms and a seg-only upper bound are shown.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config  # noqa: E402
from src.data.router import try_route  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402
from src.evaluation.report import MetricsReport  # noqa: E402
from src.evaluation.scoring import score_from_report  # noqa: E402
from src.utils.io import get_spacing, load_array, load_nifti  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402

import numpy as np  # noqa: E402


def _load_pairs(path: Path) -> tuple[list[float], list[float]]:
    """Load a ``patient,pred,gt`` CSV into paired (pred, gt) lists."""
    pred: list[float] = []
    gt: list[float] = []
    with Path(path).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = {"pred", "gt"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing column(s) {sorted(missing)}; "
                             f"expected 'patient,pred,gt'")
        for row in reader:
            pred.append(float(row["pred"]))
            gt.append(float(row["gt"]))
    return pred, gt


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CMR-MULTI predictions.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--predictions_dir", required=True, type=Path)
    parser.add_argument("--ground_truth_dir", required=True, type=Path)
    parser.add_argument("--report_name", default="metrics_report.csv")
    parser.add_argument("--ef_csv", type=Path, default=None,
                        help="patient,pred,gt CSV of LVEF values (Task 1 EF PCC).")
    parser.add_argument("--mass_csv", type=Path, default=None,
                        help="patient,pred,gt CSV of scar mass (Task 2 vPCC/RAE).")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    setup_logging(log_file=cfg.paths.logs_dir / "evaluate.log")

    report = MetricsReport()
    preds = sorted(Path(args.predictions_dir).glob("*.nii.gz"))
    print(f"Evaluating {len(preds)} prediction(s)...")

    n_eval = 0
    for pred_path in preds:
        gt_path = Path(args.ground_truth_dir) / pred_path.name
        if not gt_path.exists():
            print(f"  skip {pred_path.name}: no matching ground truth")
            continue
        sp = try_route(pred_path)
        if sp is None:
            print(f"  skip {pred_path.name}: unroutable")
            continue
        pred = load_array(pred_path, dtype=np.int16)
        gt = load_array(gt_path, dtype=np.int16)
        if pred.shape != gt.shape:
            print(f"  skip {pred_path.name}: shape {pred.shape} != {gt.shape}")
            continue
        spacing = get_spacing(load_nifti(gt_path))[:3]
        case_metrics = M.evaluate_case(pred, gt, dict(sp.labels), spacing)
        report.add_case(sp.name, case_metrics)
        n_eval += 1

    print(f"\nEvaluated {n_eval} case(s).\n")
    report.print_table()
    out = report.to_csv(cfg.paths.output_dir / args.report_name)
    print(f"\nReport saved -> {out}")

    ef_pred = ef_gt = mass_pred = mass_gt = None
    if args.ef_csv:
        ef_pred, ef_gt = _load_pairs(args.ef_csv)
    if args.mass_csv:
        mass_pred, mass_gt = _load_pairs(args.mass_csv)

    score = score_from_report(
        report,
        ef_pred=ef_pred, ef_gt=ef_gt,
        mass_pred=mass_pred, mass_gt=mass_gt,
    )
    print("\n" + score.format_table())


if __name__ == "__main__":
    main()
