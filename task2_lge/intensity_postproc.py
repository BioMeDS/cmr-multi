#!/usr/bin/env python3
# ============================================================================
# task2_lge/intensity_postproc.py
#
# Purpose:
#   Refine the SCAR label inside predicted MYO using an INTENSITY rule, and
#   combine it with the deep-learning (DL) scar in a configurable way so we can
#   ablate. LGE scar is hyper-enhanced (bright) relative to remote (healthy)
#   myocardium, so:
#     * n-SD rule: scar = MYO voxels with intensity > remote_mean + n*remote_std,
#     * FWHM rule: scar = MYO voxels with intensity > 0.5 * max(intensity in MYO).
#   "Remote" myocardium = MYO minus the current scar estimate (optionally eroded).
#
#   Combine modes (config intensity_postproc.combine):
#     dl                    -> keep DL scar (baseline; intensity unused)
#     intensity             -> replace with intensity scar
#     union                 -> DL ∪ intensity
#     intersection          -> DL ∩ intensity
#     dl_gated_by_intensity -> intensity scar restricted to a dilation of DL scar
#                              (DL localizes, intensity sets the precise extent)
#
# Inputs:   image NIfTI + its segmentation (network indices) + structures map.
# Outputs:  segmentation with a refined SCAR label (geometry preserved).
# Pipeline: milestone 5; run after stage-1/cascade, before clinical metrics.
#
# Usage: python task2_lge/intensity_postproc.py --image I --seg S --out O \
#          [--dataset Dataset021_LGE_SAX] [--method nsd|fwhm] [--combine ...]
# ============================================================================
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config, Config                  # noqa: E402
from common.io import load_label, load_volume, save_nifti      # noqa: E402
from common.postprocess_run import load_structures             # noqa: E402


def remote_myo_stats(image: np.ndarray, myo: np.ndarray, scar: np.ndarray,
                     erosion_vox: int = 1) -> tuple[float, float]:
    """Mean/std of remote (non-scar) myocardium intensity."""
    remote = myo & ~scar
    if erosion_vox > 0 and remote.any():
        remote = ndimage.binary_erosion(
            remote, ndimage.generate_binary_structure(image.ndim, 1), iterations=erosion_vox)
    vals = image[remote] if remote.any() else image[myo]
    if vals.size == 0:
        return 0.0, 1.0
    return float(vals.mean()), float(vals.std() + 1e-6)


def intensity_scar_mask(image: np.ndarray, myo: np.ndarray, dl_scar: np.ndarray,
                        method: str = "nsd", n_sd: float = 5.0,
                        erosion_vox: int = 1) -> np.ndarray:
    """Binary intensity-based scar mask within MYO."""
    if not myo.any():
        return np.zeros_like(myo)
    if method == "fwhm":
        myo_vals = image[myo]
        thr = 0.5 * float(myo_vals.max())
    else:  # n-SD above remote myocardium
        mean, std = remote_myo_stats(image, myo, dl_scar, erosion_vox)
        thr = mean + n_sd * std
    return myo & (image > thr)


def fwhm_scar_mask(image: np.ndarray, myo: np.ndarray, frac: float = 0.6,
                   axis: int = 2) -> np.ndarray:
    """Per-slice FWHM scar within myocardium: MYO voxels brighter than
    `frac * max(MYO intensity)` in that slice. Per-slice (the clinical standard)
    is robust to through-plane intensity variation, and because it is purely
    intensity-based it generalises across centers/scanners far better than a
    learned scar channel — which is what makes it a better basis for the scar
    MASS metric on unseen data (see CV: mass vPCC 0.32 DL -> 0.69 FWHM)."""
    out = np.zeros_like(myo, dtype=bool)
    if not myo.any():
        return out
    for z in range(image.shape[axis]):
        sl = tuple(z if d == axis else slice(None) for d in range(image.ndim))
        m = myo[sl]
        if m.any():
            out[sl] = m & (image[sl] > frac * float(image[sl][m].max()))
    return out


def fwhm_scar_mass_g(image: np.ndarray, seg: np.ndarray, structures: Dict[int, str],
                     spacing, frac: float = 0.6, density: float = 1.05) -> float:
    """Scar mass (g) from a per-slice FWHM intensity scar inside the PREDICTED
    myocardium (MYO ∪ SCAR labels). Same unit convention as
    clinical_metrics.scar_mass_g (volume_ml * density)."""
    from common.metrics import volume_ml
    name_to_idx = {v: k for k, v in structures.items()}
    myo_idx, scar_idx = name_to_idx.get("MYO"), name_to_idx.get("SCAR")
    if myo_idx is None:
        return 0.0
    myo = (seg == myo_idx)
    if scar_idx is not None:
        myo = myo | (seg == scar_idx)
    scar = fwhm_scar_mask(image, myo, frac)
    return float(volume_ml(scar, spacing) * density)


def combine_scar(dl: np.ndarray, intensity: np.ndarray, mode: str) -> np.ndarray:
    """Combine DL and intensity scar masks per `mode`."""
    if mode == "dl":
        return dl
    if mode == "intensity":
        return intensity
    if mode == "union":
        return dl | intensity
    if mode == "intersection":
        return dl & intensity
    if mode == "dl_gated_by_intensity":
        gate = ndimage.binary_dilation(
            dl, ndimage.generate_binary_structure(dl.ndim, 1), iterations=2)
        return intensity & gate
    raise ValueError(f"unknown combine mode: {mode}")


def refine_scar(image: np.ndarray, seg: np.ndarray, structures: Dict[int, str],
                method: str = "nsd", n_sd: float = 5.0, combine: str = "dl",
                erosion_vox: int = 1) -> np.ndarray:
    """Return a copy of `seg` with the SCAR label refined by intensity + combine."""
    name_to_idx = {v: k for k, v in structures.items()}
    if "SCAR" not in name_to_idx or "MYO" not in name_to_idx:
        return seg
    myo_idx, scar_idx = name_to_idx["MYO"], name_to_idx["SCAR"]
    myo = (seg == myo_idx) | (seg == scar_idx)        # scar sits within myocardium
    dl_scar = seg == scar_idx
    intensity = intensity_scar_mask(image, myo, dl_scar, method, n_sd, erosion_vox)
    final = combine_scar(dl_scar, intensity, combine)

    out = seg.copy()
    out[(out == scar_idx)] = myo_idx                  # reset, then re-stamp scar within myo
    out[final & myo] = scar_idx
    return out


def refine_file(cfg: Config, image_path: Path, seg_path: Path, out_path: Path,
                dataset: str, method: Optional[str] = None, n_sd: Optional[float] = None,
                combine: Optional[str] = None) -> None:
    ip = cfg.get("intensity_postproc", default={})
    img = load_volume(image_path, dtype=np.float32)
    seg = load_label(seg_path)
    structures = load_structures(cfg, dataset)
    refined = refine_scar(
        img.data, seg.data, structures,
        method=method or ip.get("method", "nsd"),
        n_sd=float(n_sd if n_sd is not None else ip.get("n_sd", 5.0)),
        combine=combine or ip.get("combine", "dl"),
        erosion_vox=int(ip.get("remote_erosion_vox", 1)))
    save_nifti(refined.astype(np.uint8), seg.affine, out_path, dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description="LGE intensity-based scar refinement.")
    ap.add_argument("--image", required=True)
    ap.add_argument("--seg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="Dataset021_LGE_SAX")
    ap.add_argument("--method", default=None, choices=[None, "nsd", "fwhm"])
    ap.add_argument("--n-sd", type=float, default=None)
    ap.add_argument("--combine", default=None,
                    choices=[None, "dl", "intensity", "union", "intersection",
                             "dl_gated_by_intensity"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    refine_file(cfg, Path(args.image), Path(args.seg), Path(args.out), args.dataset,
                method=args.method, n_sd=args.n_sd, combine=args.combine)


if __name__ == "__main__":
    main()
