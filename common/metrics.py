# ============================================================================
# common/metrics.py
#
# Purpose:
#   The OFFICIAL CMR-MULTI evaluation metrics (spec §8), implemented directly
#   (no medpy/black boxes) so we know exactly what is computed:
#     * DSC  — Dice similarity coefficient (both tasks).
#     * HD   — full Hausdorff distance, in mm (Task 1).
#     * ASD  — average symmetric surface distance, in mm (Task 1).
#     * HD95 — 95th-percentile Hausdorff, internal diagnostic.
#     * PCC / vPCC — Pearson correlation (EF / scar mass).
#     * RAE  — relative absolute error (scar mass), excluding zero-GT patients.
#
#   Distances use PHYSICAL spacing in mm from the NIfTI affine (never voxel
#   counts on a resampled grid). Surface voxels come from skimage find_boundaries;
#   nearest-neighbour distances use scipy cKDTree.
#
# Inputs:   binary/integer label arrays + spacing (mm) per spatial axis.
# Outputs:  scalar metrics / per-structure dicts.
# Pipeline: used by evaluate.py and task*/clinical_metrics.py; unit-tested in
#           tests/test_metrics.py.
# ============================================================================
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import pearsonr
from skimage.segmentation import find_boundaries


# ----------------------------------------------------------------------------
# Volume (physical)
# ----------------------------------------------------------------------------
def voxel_volume_mm3(spacing: Sequence[float]) -> float:
    return float(np.prod(np.asarray(spacing, dtype=float)))


def volume_ml(mask: np.ndarray, spacing: Sequence[float]) -> float:
    """Physical volume of a binary mask in millilitres (1 mL = 1000 mm^3)."""
    return float(mask.sum()) * voxel_volume_mm3(spacing) / 1000.0


# ----------------------------------------------------------------------------
# Overlap
# ----------------------------------------------------------------------------
def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """2|P∩G| / (|P|+|G|). Two empty masks -> 1.0 (perfect agreement)."""
    p, g = pred.astype(bool), gt.astype(bool)
    denom = p.sum() + g.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * (p & g).sum() / denom)


# ----------------------------------------------------------------------------
# Surface distances (mm)
# ----------------------------------------------------------------------------
def surface_points(mask: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Physical (mm) coordinates of the inner-boundary voxels of a binary mask."""
    border = find_boundaries(mask.astype(bool), mode="inner")
    pts = np.argwhere(border).astype(np.float64)
    if pts.size:
        pts *= np.asarray(spacing, dtype=np.float64)
    return pts


def directed_surface_distances(pred: np.ndarray, gt: np.ndarray,
                               spacing: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (d_pred->gt, d_gt->pred): for every surface point of one mask, the
    nearest-neighbour distance (mm) to the other mask's surface. Caller must
    ensure both masks are non-empty.
    """
    sp = surface_points(pred, spacing)
    sg = surface_points(gt, spacing)
    if sp.size == 0 or sg.size == 0:
        raise ValueError("empty surface — handle empty masks before calling")
    d_pg, _ = cKDTree(sg).query(sp)
    d_gp, _ = cKDTree(sp).query(sg)
    return d_pg, d_gp


def hausdorff(d_pg: np.ndarray, d_gp: np.ndarray) -> float:
    """Full HD = max of the two directed maxima (mm)."""
    return float(max(d_pg.max(), d_gp.max()))


def hausdorff95(d_pg: np.ndarray, d_gp: np.ndarray) -> float:
    """95th-percentile HD over all directed distances (mm)."""
    return float(np.percentile(np.concatenate([d_pg, d_gp]), 95))


def asd(d_pg: np.ndarray, d_gp: np.ndarray) -> float:
    """Average Symmetric Surface Distance: mean of all directed distances (mm)."""
    return float(np.concatenate([d_pg, d_gp]).mean())


# ----------------------------------------------------------------------------
# Per-structure segmentation metrics with §8.1 empty-mask handling
# ----------------------------------------------------------------------------
@dataclass
class StructureMetrics:
    dice: float
    hd: float
    asd: float
    hd95: float
    present_gt: bool
    present_pred: bool


def structure_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray, spacing: Sequence[float],
                      hd_penalty_mm: float = 373.0, compute_distances: bool = True
                      ) -> StructureMetrics:
    """
    Metrics for ONE binary structure, applying spec §8.1 absence rules:
      * absent in BOTH  -> DSC=1, HD=ASD=HD95=0 (perfect),
      * present in only one (FP or FN) -> DSC=0, HD=ASD=HD95=penalty,
      * present in both -> computed values.
    """
    p, g = pred_bin.astype(bool), gt_bin.astype(bool)
    pp, gg = bool(p.any()), bool(g.any())
    d = dice(p, g)

    if not pp and not gg:
        return StructureMetrics(1.0, 0.0, 0.0, 0.0, gg, pp)
    if not pp or not gg:
        pen = float(hd_penalty_mm)
        return StructureMetrics(0.0, pen, pen, pen, gg, pp)

    if not compute_distances:
        return StructureMetrics(d, float("nan"), float("nan"), float("nan"), gg, pp)
    d_pg, d_gp = directed_surface_distances(p, g, spacing)
    return StructureMetrics(d, hausdorff(d_pg, d_gp), asd(d_pg, d_gp),
                            hausdorff95(d_pg, d_gp), gg, pp)


def evaluate_label_pair(pred_label: np.ndarray, gt_label: np.ndarray,
                        structures: Dict[int, str], spacing: Sequence[float],
                        hd_penalty_mm: float = 373.0, compute_distances: bool = True
                        ) -> Dict[str, StructureMetrics]:
    """
    Per-structure metrics for a predicted vs GT integer label volume. `structures`
    maps network index -> canonical name; background (index 0) is skipped.
    """
    out: Dict[str, StructureMetrics] = {}
    for idx, name in structures.items():
        if idx == 0 or name == "background":
            continue
        out[name] = structure_metrics(pred_label == idx, gt_label == idx, spacing,
                                       hd_penalty_mm, compute_distances)
    return out


# ----------------------------------------------------------------------------
# Clinical correlation metrics
# ----------------------------------------------------------------------------
def pearson_cc(pred: Sequence[float], gt: Sequence[float]) -> float:
    """Pearson correlation coefficient (PCC / vPCC). Needs >=2 finite pairs."""
    p, g = np.asarray(pred, float), np.asarray(gt, float)
    m = np.isfinite(p) & np.isfinite(g)
    if m.sum() < 2 or np.std(p[m]) == 0 or np.std(g[m]) == 0:
        return float("nan")
    return float(pearsonr(p[m], g[m])[0])


def relative_absolute_error(pred: Sequence[float], gt: Sequence[float]) -> float:
    """
    RAE = mean(|pred_i - gt_i| / |gt_i|) over patients with gt_i > 0
    (zero-GT patients are undefined and excluded, per §8.3).
    """
    p, g = np.asarray(pred, float), np.asarray(gt, float)
    m = np.isfinite(p) & np.isfinite(g) & (np.abs(g) > 0)
    if not m.any():
        return float("nan")
    return float(np.mean(np.abs(p[m] - g[m]) / np.abs(g[m])))


def mean_absolute_error(pred: Sequence[float], gt: Sequence[float]) -> float:
    p, g = np.asarray(pred, float), np.asarray(gt, float)
    m = np.isfinite(p) & np.isfinite(g)
    return float(np.mean(np.abs(p[m] - g[m]))) if m.any() else float("nan")


# ----------------------------------------------------------------------------
# Aggregation helpers
# ----------------------------------------------------------------------------
def aggregate_structure_metrics(per_case: List[Dict[str, StructureMetrics]]
                                ) -> Dict[str, Dict[str, float]]:
    """Mean each metric per structure across cases, plus a 'mean_fg' over structures."""
    names: List[str] = []
    for c in per_case:
        for n in c:
            if n not in names:
                names.append(n)
    summary: Dict[str, Dict[str, float]] = {}
    for n in names:
        ds = [c[n].dice for c in per_case if n in c]
        hd = [c[n].hd for c in per_case if n in c and np.isfinite(c[n].hd)]
        ad = [c[n].asd for c in per_case if n in c and np.isfinite(c[n].asd)]
        h95 = [c[n].hd95 for c in per_case if n in c and np.isfinite(c[n].hd95)]
        summary[n] = {
            "dice": float(np.mean(ds)) if ds else float("nan"),
            "hd": float(np.mean(hd)) if hd else float("nan"),
            "asd": float(np.mean(ad)) if ad else float("nan"),
            "hd95": float(np.mean(h95)) if h95 else float("nan"),
        }
    if summary:
        summary["mean_fg"] = {
            k: float(np.nanmean([summary[n][k] for n in summary]))
            for k in ("dice", "hd", "asd", "hd95")}
    return summary
