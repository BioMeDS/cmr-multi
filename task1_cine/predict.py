#!/usr/bin/env python3
# ============================================================================
# task1_cine/predict.py
#
# Purpose:
#   Inference CLI for the Cine datasets: 5-fold ensemble + mirroring TTA via
#   common/nnunet_predict, then optional anatomical post-processing.
#
# Usage:
#   python task1_cine/predict.py --dataset Dataset011_CINE_SAX \
#       --in <imagesTs> --out <pred_dir> [--folds 0 1 2 3 4] [--no-tta] \
#       [--device cuda] [--postprocess]
# ============================================================================
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config                  # noqa: E402
from common.nnunet_predict import predict_folder        # noqa: E402
from common.postprocess_run import postprocess_folder   # noqa: E402
from task1_cine.postprocess import RULES                # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Task-1 Cine inference (+postproc).")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--in", dest="in_dir", required=True)
    ap.add_argument("--out", dest="out_dir", required=True)
    ap.add_argument("--trainer", default="nnUNetTrainerCMR")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--no-tta", action="store_true", help="disable mirroring TTA")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--postprocess", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw_out = Path(args.out_dir)
    predict_folder(cfg, args.dataset, Path(args.in_dir), raw_out, trainer=args.trainer,
                   folds=tuple(args.folds), tta=not args.no_tta, device=args.device,
                   checkpoint=args.checkpoint)
    if args.postprocess and args.dataset in RULES:
        postprocess_folder(cfg, args.dataset, raw_out, raw_out.parent / (raw_out.name + "_pp"),
                           RULES[args.dataset])


if __name__ == "__main__":
    main()
