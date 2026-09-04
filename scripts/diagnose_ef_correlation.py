#!/usr/bin/env python3
# ============================================================================
# scripts/diagnose_ef_correlation.py
#
# Purpose:
#   Settle the question: is the near-zero correlation between our computed LVEF
#   and the spreadsheet LVEF a CODE bug (wrong patient pairing / wrong LV label)
#   or a genuine data/definition mismatch?
#
#   It computes EF directly from the PROVIDED (ground-truth) SAX annotation masks
#   — no model, no training — so segmentation quality is removed as a variable.
#   Because EF = (EDV - ESV) / EDV is a pure volume RATIO, voxel spacing cancels;
#   we just count LV voxels per cardiac phase.
#
#   It checks the two "is it a code bug?" hypotheses head-on:
#     1. PATIENT PAIRING  — pairs each spreadsheet row to its mask via the xlsx's
#        own `anno_path` column (ground truth for the mapping), and separately by
#        naive filename-stem matching, and reports whether they agree.
#     2. WRONG LV LABEL   — recomputes EF for every candidate raw label so you can
#        see if one label suddenly correlates (raw SAX convention is LV=2, MYO=1).
#
# Output: a side-by-side table + Pearson r for each label choice. If any r jumps
#   to a high value, it's a code bug (fixable). If all stay near zero, it's a real
#   data/definition mismatch (the deferral is justified).
#
# Run:
#   .venv/bin/python scripts/diagnose_ef_correlation.py
# ============================================================================
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config              # noqa: E402
from common.cine_temporal import decode_cine, parse_lvef  # noqa: E402
from scipy.stats import pearsonr                   # noqa: E402


def ef_from_mask(mask_path: Path, lv_idx: int):
    """EF (%) from a packed CINE-SAX label mask for a given LV label integer.

    Returns (ef, edv_vox, esv_vox, n_empty_phases). Spacing cancels in the ratio,
    so we work in voxel counts. Returns None if the label never appears.
    """
    arr = np.asarray(nib.load(str(mask_path)).dataobj)
    dec = decode_cine(arr.astype(np.float32))          # detect #phases T
    lab4 = dec.reshape(arr)                             # (H, W, S, T)
    vols = [(lab4[:, :, :, p] == lv_idx).sum() for p in range(dec.n_phases)]
    vols = np.asarray(vols, dtype=np.float64)
    if vols.max() == 0:
        return None
    edv, esv = float(vols.max()), float(vols.min())
    ef = (edv - esv) / edv * 100.0
    return ef, edv, esv, int((vols == 0).sum())


def main() -> int:
    cfg = load_config()
    anno_root = cfg.view_dir("CINE", "SAX_TR")  # .../CINE_MULTI/SAX_TR
    data_root = cfg.data_root
    df = pd.read_excel(cfg.xlsx_path("CINE"), sheet_name="SAX")
    print(f"spreadsheet rows: {len(df)}   columns: {list(df.columns)}\n")

    # ---- Hypothesis 1: patient pairing ------------------------------------
    # Ground-truth mapping comes straight from the xlsx `anno_path` column.
    rows = []
    pairing_disagreements = 0
    for _, r in df.iterrows():
        pid = int(r["patient_id"])
        gt = parse_lvef(r.get("LVEF"))
        # (a) mapping the code TRUSTS: the xlsx's own anno_path
        mask_by_xlsx = data_root / str(r["anno_path"])
        # (b) naive stem mapping some scripts use: patient_id -> CINE_SAX_{pid:03d}
        mask_by_stem = anno_root / "anno" / f"CINE_SAX_{pid:03d}.nii.gz"
        if mask_by_xlsx.resolve() != mask_by_stem.resolve():
            pairing_disagreements += 1
        rows.append((pid, gt, mask_by_xlsx, mask_by_stem.exists() and
                     mask_by_stem.resolve() == mask_by_xlsx.resolve()))
    print("HYPOTHESIS 1 — patient pairing")
    print(f"  rows where xlsx-path and naive-stem pairing DISAGREE: "
          f"{pairing_disagreements}/{len(df)}")
    print("  (0 disagreements => pairing is NOT the bug)\n")

    # ---- Hypothesis 2: which LV label? ------------------------------------
    # Raw SAX annotation convention per config: {1: MYO, 2: LV, 3: RV}.
    # Try every plausible label so a mislabel would reveal itself as high r.
    for lv_idx in (1, 2, 3):
        gts, efs, empties = [], [], 0
        for pid, gt, mpath, _ok in rows:
            if gt is None or not mpath.exists():
                continue
            res = ef_from_mask(mpath, lv_idx)
            if res is None:
                continue
            ef, _edv, _esv, n_empty = res
            gts.append(gt); efs.append(ef); empties += (n_empty > 0)
        gts, efs = np.asarray(gts), np.asarray(efs)
        # full set
        r_all = pearsonr(efs, gts)[0] if len(gts) > 1 else float("nan")
        # "clean" subset: drop cases with any empty phase (ESV=0 -> EF pinned 100%)
        role = {1: "MYO", 2: "LV", 3: "RV"}.get(lv_idx, "?")
        # recompute clean by re-filtering
        cg, ce = [], []
        for pid, gt, mpath, _ok in rows:
            if gt is None or not mpath.exists():
                continue
            res = ef_from_mask(mpath, lv_idx)
            if res is None:
                continue
            ef, _edv, esv, n_empty = res
            if n_empty == 0 and esv > 0:
                cg.append(gt); ce.append(ef)
        r_clean = pearsonr(np.asarray(ce), np.asarray(cg))[0] if len(cg) > 1 else float("nan")
        print(f"HYPOTHESIS 2 — raw label {lv_idx} (={role})")
        print(f"  n={len(gts):3d}  Pearson r (all)   = {r_all:+.3f}")
        print(f"  n={len(cg):3d}  Pearson r (clean) = {r_clean:+.3f}  "
              f"[cases with an empty phase: {empties}]")
        if len(efs):
            print(f"  predicted EF range: {efs.min():.1f}..{efs.max():.1f}%   "
                  f"GT range: {gts.min():.1f}..{gts.max():.1f}%")
        print()

    # ---- sample side-by-side (LV=2, the correct raw label) ----------------
    print("SAMPLE (raw label 2 = LV): patient_id  GT_EF  pred_EF")
    shown = 0
    for pid, gt, mpath, _ok in rows:
        if gt is None or not mpath.exists() or shown >= 15:
            continue
        res = ef_from_mask(mpath, 2)
        if res is None:
            continue
        ef, edv, esv, n_empty = res
        flag = "  <- empty phase(s)" if n_empty else ""
        print(f"  {pid:3d}   {gt:5.1f}%   {ef:5.1f}%{flag}")
        shown += 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
