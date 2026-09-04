#!/usr/bin/env python3
# ============================================================================
# scripts/smoke_test.py
#
# Purpose:
#   Prove the evaluation pipeline wiring end-to-end on 2-3 real cases WITHOUT a
#   GPU: convert a tiny subset, synthesize an imperfect "prediction" by eroding
#   the GT labels, post-process it, then run the official §8 metrics + the LGE
#   scar clinical metrics via evaluate.py. Asserts the outputs are sane.
#
#   This is the wiring smoke for milestones 1-2 + 4 + 6 (conversion → post-proc →
#   metrics). GPU-dependent training/inference are smoke-tested separately
#   (see reports/03,04,05).
#
# Usage: python scripts/smoke_test.py [--n 3]
# ============================================================================
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config                       # noqa: E402
from common.io import load_label, save_like                 # noqa: E402
from common.nnunet_convert import convert_dataset           # noqa: E402
from common.postprocess_run import load_structures, postprocess_folder  # noqa: E402
from evaluate import evaluate_dataset                       # noqa: E402
from task2_lge.postprocess import RULES as LGE_RULES        # noqa: E402


def _perturb_prediction(gt_dir: Path, pred_dir: Path, structures) -> None:
    """Erode each foreground label by 1 voxel to mimic an imperfect prediction."""
    pred_dir.mkdir(parents=True, exist_ok=True)
    fg = [i for i in structures if i != 0]
    for p in sorted(gt_dir.glob("*.nii.gz")):
        vol = load_label(p)
        out = np.zeros_like(vol.data)
        for idx in fg:
            m = vol.data == idx
            if m.any():
                out[ndimage.binary_erosion(m, iterations=1)] = idx
        save_like(out, vol, pred_dir / p.name, dtype="uint8")


def main() -> None:
    ap = argparse.ArgumentParser(description="CMR-MULTI evaluation smoke test.")
    ap.add_argument("--n", type=int, default=3, help="patients per dataset")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    dataset = "Dataset021_LGE_SAX"

    print(f"[1/4] convert {dataset} (first {args.n} patients with scar)…")
    # Patients 6,9,10,11 carry scar; take a window that includes some.
    convert_dataset(cfg, dataset, limit=max(args.n, 6), verbose=False)
    gt_dir = cfg.nnunet_raw / dataset / "labelsTr"
    structures = load_structures(cfg, dataset)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pred_raw, pred_pp, out = td / "pred", td / "pred_pp", td / "out"
        print("[2/4] synthesize imperfect prediction (erode GT labels)…")
        _perturb_prediction(gt_dir, pred_raw, structures)

        print("[3/4] anatomical post-processing…")
        postprocess_folder(cfg, dataset, pred_raw, pred_pp, LGE_RULES[dataset], verbose=False)

        print("[4/4] evaluate (official §8 metrics + scar mass)…")
        res = evaluate_dataset(cfg, dataset, pred_pp, gt_dir, out, compute_distances=True)

        # --- sanity assertions ------------------------------------------------
        summ = res["summary"]
        d = summ["mean_fg"]["dice"]
        assert 0.0 < d < 1.0, f"expected imperfect Dice in (0,1), got {d}"
        assert summ["mean_fg"]["hd"] > 0, "HD should be >0 for an eroded prediction"
        assert (out / "results_per_patient.csv").exists()
        assert (out / "results_summary.csv").exists()
        print(f"\nSMOKE PASS — mean_fg Dice={d:.3f}, HD={summ['mean_fg']['hd']:.2f}mm, "
              f"clinical={res['clinical']}")


if __name__ == "__main__":
    main()
