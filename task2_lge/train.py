#!/usr/bin/env python3
# ============================================================================
# task2_lge/train.py
#
# Purpose:
#   CLI to plan (ResEnc) + preprocess + train the Task-2 LGE datasets with our
#   GIN/histogram-matching trainer. Wraps the nnU-Net CLI via common/nnunet_run.
#
# Pipeline: milestone 3+. Real training needs a GPU; use --device cpu only for
#           the smoke wiring test.
#
# Usage:
#   python task2_lge/train.py plan    --datasets Dataset021_LGE_SAX
#   python task2_lge/train.py train   --dataset  Dataset021_LGE_SAX --fold 0
#   python task2_lge/train.py train   --dataset  Dataset021_LGE_SAX --fold 0 \
#          --trainer nnUNetTrainerCMRScar --device cpu
# ============================================================================
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config                       # noqa: E402
from common.nnunet_run import plan_and_preprocess, train    # noqa: E402

LGE_DATASETS = ["Dataset021_LGE_SAX","Dataset022_LGE_2CH","Dataset023_LGE_4CH","Dataset024_LGE_RAS"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Task-2 LGE: plan/train via nnU-Net ResEnc.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan", help="ResEnc plan + preprocess")
    p.add_argument("--datasets", nargs="*", default=LGE_DATASETS)
    p.add_argument("--np", type=int, default=4)
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--no-pp", action="store_true",
                   help="re-plan only, reuse existing preprocessed data")

    t = sub.add_parser("train", help="train one fold with our trainer")
    t.add_argument("--dataset", required=True)
    t.add_argument("--fold", type=int, default=0)
    t.add_argument("--trainer", default="nnUNetTrainerCMRLGE")
    t.add_argument("--device", default="cuda")
    t.add_argument("--config", default=None, help="override nnU-Net config (3d_fullres/2d)")
    t.add_argument("--gpu", type=int, default=None,
                    help="CUDA device index (default: config.yaml compute.gpu_id)")

    ap.add_argument("--cmr-config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.cmr_config)

    if args.cmd == "plan":
        for ds in args.datasets:
            plan_and_preprocess(cfg, ds, np_procs=args.np,
                                verify_integrity=not args.no_verify, no_pp=args.no_pp)
    elif args.cmd == "train":
        train(cfg, args.dataset, fold=args.fold, trainer=args.trainer,
              configuration=args.config, device=args.device, gpu=args.gpu)


if __name__ == "__main__":
    main()
