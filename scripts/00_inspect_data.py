#!/usr/bin/env python3
# ============================================================================
# scripts/00_inspect_data.py
#
# Purpose:
#   Milestone-1 data inspection. Verifies on-disk reality BEFORE any code that
#   depends on it (spec §11). Produces a written report covering:
#     1. exact on-disk folder names / casing,
#     2. per-view unique label IDs + per-label voxel fractions,
#        with an explicit Cine-SAX MYO/LV "swap" check (ring/hole heuristic),
#     3. SAX temporal structure (3D vs 4D; ED/ES given or to be derived),
#     4. whether CINE and LGE share patient IDs (pairing yes/no),
#     5. columns present in each dataset.xlsx sheet.
#
# Inputs:   config.yaml (data layout) + the NIfTI/xlsx files on disk.
# Outputs:  prints to stdout AND writes reports/data_inspection_report.md.
# Pipeline: run FIRST. Findings feed the label tables in config.yaml/§5.
#
# Usage:    python scripts/00_inspect_data.py [--samples N] [--config path]
# ============================================================================
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import ndimage

# Make `common` importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config, Config            # noqa: E402
from common.io import load_label, load_volume            # noqa: E402


# ----------------------------------------------------------------------------
# Small report buffer: collects lines and mirrors them to stdout.
# ----------------------------------------------------------------------------
class Report:
    def __init__(self) -> None:
        self.lines: List[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n")


def list_cases(image_dir: Path) -> List[Path]:
    return sorted(image_dir.glob("*.nii.gz"))


def case_id_number(stem: str) -> str:
    """Extract the trailing numeric ID, e.g. 'CINE_SAX_001' -> '001'."""
    parts = stem.replace(".nii", "").split("_")
    return parts[-1] if parts else stem


# ----------------------------------------------------------------------------
# SAX MYO/LV swap detection via a ring/hole heuristic.
#
# The myocardium is a RING enclosing the LV blood pool. If we fill the holes of
# a candidate ring label (per 2D slice), the filled-in "hole" voxels should
# coincide with the cavity label. Whichever of labels {1,2} acts as the ring
# (its holes overlap the OTHER label) is the myocardium.
# ----------------------------------------------------------------------------
def ring_hole_score(ring_mask: np.ndarray, cavity_mask: np.ndarray) -> float:
    """Fraction of `cavity_mask` voxels that fall inside the holes of `ring_mask`.

    Operates slice-by-slice on the last spatial axis of a 3D volume.
    """
    if ring_mask.ndim == 4:  # 3D+t: use first phase for geometry
        ring_mask, cavity_mask = ring_mask[..., 0], cavity_mask[..., 0]
    holes = np.zeros_like(ring_mask, dtype=bool)
    # Iterate over the smallest axis (slice axis for a SAX stack is usually axis 2).
    slice_axis = int(np.argmin(ring_mask.shape))
    ring_s = np.moveaxis(ring_mask, slice_axis, 0)
    holes_s = np.moveaxis(holes, slice_axis, 0)
    for i in range(ring_s.shape[0]):
        filled = ndimage.binary_fill_holes(ring_s[i] > 0)
        holes_s[i] = filled & ~(ring_s[i] > 0)
    holes = np.moveaxis(holes_s, 0, slice_axis)
    cav = cavity_mask > 0
    n = int(cav.sum())
    return float((holes & cav).sum()) / n if n else 0.0


def detect_sax_swap(anno_paths: List[Path]) -> Dict[str, float]:
    """
    For SAX cases with labels {1,2,...}, decide whether label 1 or label 2 is the
    myocardium (ring). Returns mean hole-scores for both hypotheses.
      score_1_is_ring : mean fraction of label-2 inside holes of label-1.
      score_2_is_ring : mean fraction of label-1 inside holes of label-2.
    The larger one identifies the myocardium label.
    """
    s1, s2 = [], []
    for p in anno_paths:
        lab = load_label(p).data
        m1, m2 = (lab == 1), (lab == 2)
        if m1.sum() == 0 or m2.sum() == 0:
            continue
        s1.append(ring_hole_score(m1.astype(np.uint8), m2.astype(np.uint8)))
        s2.append(ring_hole_score(m2.astype(np.uint8), m1.astype(np.uint8)))
    return {
        "score_label1_is_ring(MYO)": float(np.mean(s1)) if s1 else float("nan"),
        "score_label2_is_ring(MYO)": float(np.mean(s2)) if s2 else float("nan"),
        "n_cases_used": len(s1),
    }


def inspect_view(cfg: Config, seq: str, view: str, n_samples: int, R: Report) -> Dict:
    """Inspect one view: file counts, label IDs, voxel fractions, image geometry."""
    image_dir, anno_dir = cfg.image_dir(seq, view), cfg.anno_dir(seq, view)
    images = list_cases(image_dir)
    annos = list_cases(anno_dir)
    sample_annos = annos[:n_samples]
    sample_images = images[:n_samples]

    R(f"### {seq} / {view}")
    R(f"- image dir : `{image_dir}`")
    R(f"- images={len(images)}  annos={len(annos)}")

    # ---- label IDs + voxel fractions (aggregate over samples) --------------
    label_voxels: Dict[int, int] = defaultdict(int)
    total_fg = 0
    per_case_labels: List[Tuple[str, List[int]]] = []
    for p in sample_annos:
        lab = load_label(p).data
        uniq = [int(u) for u in np.unique(lab)]
        per_case_labels.append((p.stem, uniq))
        for u in uniq:
            if u == 0:
                continue
            c = int((lab == u).sum())
            label_voxels[u] += c
            total_fg += c

    R(f"- unique labels per case (first {len(sample_annos)}):")
    for stem, uniq in per_case_labels:
        R(f"    {stem}: {uniq}")
    R(f"- aggregate foreground voxel fraction per label:")
    for u in sorted(label_voxels):
        frac = label_voxels[u] / total_fg if total_fg else 0.0
        R(f"    label {u}: {frac*100:5.1f}%  ({label_voxels[u]} vox)")

    # ---- image geometry (ndim / shape / spacing) ---------------------------
    R(f"- image geometry (first {len(sample_images)}):")
    geom = []
    for p in sample_images:
        v = load_volume(p)
        geom.append(v.ndim)
        R(f"    {p.stem}: ndim={v.ndim} shape={v.shape} spacing={tuple(round(s,3) for s in v.spacing)}")
    R("")

    return {
        "seq": seq, "view": view, "n_images": len(images), "n_annos": len(annos),
        "labels": sorted(label_voxels), "image_ndims": geom,
        "label_fractions": {u: label_voxels[u] / total_fg if total_fg else 0.0
                            for u in sorted(label_voxels)},
        "case_ids": {case_id_number(p.stem) for p in images},
    }


def inspect_xlsx(cfg: Config, seq: str, R: Report) -> None:
    import pandas as pd
    path = cfg.xlsx_path(seq)
    R(f"### {seq} xlsx: `{path.name}`  (exists={path.exists()})")
    if not path.exists():
        R("  (missing)\n")
        return
    xls = pd.ExcelFile(path)
    R(f"- sheets: {xls.sheet_names}")
    for sheet in xls.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet)
        R(f"  - sheet '{sheet}': {df.shape[0]} rows, columns = {list(df.columns)}")
        # Show first row as a sample of value formats.
        if len(df):
            sample = {c: df.iloc[0][c] for c in df.columns}
            R(f"      first row: {sample}")
    R("")


def main() -> None:
    ap = argparse.ArgumentParser(description="CMR-MULTI milestone-1 data inspection.")
    ap.add_argument("--samples", type=int, default=5, help="annotations sampled per view")
    ap.add_argument("--config", type=str, default=None, help="path to config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    R = Report()

    R("# CMR-MULTI — Data Inspection Report")
    R("")
    R(f"- data_root: `{cfg.data_root}`  (exists={cfg.data_root.exists()})")
    R(f"- samples per view: {args.samples}")
    R("")

    # 1+2+3. Per-view inspection.
    R("## 1-3. Per-view labels, voxel fractions, and image geometry")
    R("")
    view_info: Dict[str, Dict] = {}
    for seq in cfg.sequence_names():
        for view in cfg.sequences[seq]["views"]:
            info = inspect_view(cfg, seq, view, args.samples, R)
            view_info[f"{seq}/{view}"] = info

    # SAX swap check (CINE + LGE).
    R("## SAX MYO/LV swap check (ring/hole heuristic)")
    R("")
    for seq in cfg.sequence_names():
        if "SAX_TR" not in cfg.sequences[seq]["views"]:
            continue
        annos = list_cases(cfg.anno_dir(seq, "SAX_TR"))[: args.samples]
        res = detect_sax_swap(annos)
        winner = ("label 1" if res["score_label1_is_ring(MYO)"] >= res["score_label2_is_ring(MYO)"]
                  else "label 2")
        R(f"### {seq} SAX")
        for k, v in res.items():
            R(f"- {k}: {v}")
        R(f"- => **myocardium (ring) is {winner}**  "
          f"=> LV cavity is {'label 2' if winner == 'label 1' else 'label 1'}")
        R("")

    # 4. CINE<->LGE pairing.
    R("## 4. CINE <-> LGE patient-ID pairing")
    R("")
    cine_ids = set().union(*[v["case_ids"] for k, v in view_info.items() if k.startswith("CINE")]) \
        if any(k.startswith("CINE") for k in view_info) else set()
    lge_ids = set().union(*[v["case_ids"] for k, v in view_info.items() if k.startswith("LGE")]) \
        if any(k.startswith("LGE") for k in view_info) else set()
    overlap = sorted(cine_ids & lge_ids)
    R(f"- CINE patient IDs ({len(cine_ids)}): {sorted(cine_ids)[:10]}...")
    R(f"- LGE  patient IDs ({len(lge_ids)}): {sorted(lge_ids)[:10]}...")
    R(f"- intersection size: {len(overlap)}")
    R(f"- => pairing by numeric ID: {'POSSIBLE (overlap found)' if overlap else 'NONE (disjoint IDs)'}")
    R("")

    # 5. xlsx columns.
    R("## 5. dataset.xlsx sheet columns")
    R("")
    for seq in cfg.sequence_names():
        inspect_xlsx(cfg, seq, R)

    out = cfg.repo_root / "reports" / "data_inspection_report.md"
    R.save(out)
    print(f"\n[written] {out}")


if __name__ == "__main__":
    main()
