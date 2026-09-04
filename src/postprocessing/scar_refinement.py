"""Hybrid DL + signal-based scar refinement for LGE.

Scar appears hyper-enhanced relative to *remote* (non-scarred) myocardium. We
estimate the remote myocardium statistics from myocardium voxels the network did
NOT call scar, threshold the LGE intensity (default: mean + n·SD), and combine
the signal-based mask with the DL prediction.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from src.data.registry import SubProblem

logger = logging.getLogger(__name__)


def _label_for(sp: SubProblem, structure: str) -> int | None:
    for idx, name in sp.labels.items():
        if name == structure:
            return idx
    return None


def signal_threshold_scar(
    image: np.ndarray,
    myo_mask: np.ndarray,
    dl_scar_mask: np.ndarray,
    n_std: float = 5.0,
) -> np.ndarray:
    """Signal-based scar mask via the n-SD rule over remote myocardium.

    Args:
        image: LGE intensity volume.
        myo_mask: Boolean myocardium mask (myo + scar).
        dl_scar_mask: Boolean DL scar prediction (excluded from "remote").
        n_std: SD multiplier above remote-myocardium mean.

    Returns:
        Boolean signal-based scar mask, restricted to myocardium.
    """
    remote = myo_mask & ~dl_scar_mask
    if remote.sum() < 10:
        remote = myo_mask  # too little remote tissue; use all myocardium
    if not remote.any():
        return np.zeros_like(myo_mask, dtype=bool)
    vals = image[remote].astype(float)
    thr = vals.mean() + n_std * vals.std()
    return (image > thr) & myo_mask


def fwhm_threshold_scar(image: np.ndarray, myo_mask: np.ndarray) -> np.ndarray:
    """Full-width-half-maximum fallback: voxels above half the myo max."""
    if not myo_mask.any():
        return np.zeros_like(myo_mask, dtype=bool)
    thr = 0.5 * float(image[myo_mask].max())
    return (image > thr) & myo_mask


def refine_scar(
    seg: np.ndarray,
    image: np.ndarray | None,
    sp: SubProblem,
    n_std: float = 5.0,
    method: str = "5SD",
    closing_radius: int = 1,
) -> np.ndarray:
    """Refine the scar label using image signal, intersecting with DL output.

    Returns the segmentation unchanged when the sub-problem has no scar label or
    no image is supplied.
    """
    scar = _label_for(sp, "scar")
    myo = _label_for(sp, "lv_myo")
    if scar is None or myo is None or image is None:
        return seg
    if image.shape != seg.shape:
        logger.warning("scar refinement skipped: image/seg shape mismatch.")
        return seg

    out = seg.copy()
    dl_scar = seg == scar
    myo_mask = (seg == myo) | dl_scar

    if method.upper().startswith("5SD") or method.upper() == "NSD":
        signal = signal_threshold_scar(image, myo_mask, dl_scar, n_std)
    else:
        signal = fwhm_threshold_scar(image, myo_mask)

    refined = dl_scar & signal  # intersection of DL and signal evidence
    if closing_radius > 0 and refined.any():
        refined = ndimage.binary_closing(refined, iterations=closing_radius)
        refined &= myo_mask

    # Voxels demoted from scar revert to myocardium.
    out[(dl_scar) & (~refined)] = myo
    out[refined] = scar
    return out
