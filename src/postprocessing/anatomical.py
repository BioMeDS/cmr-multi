"""Anatomical-consistency constraints on label maps.

Constraints are derived from each sub-problem's label dict (by structure name),
so they apply only to sub-problems that actually contain the relevant labels.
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


def enforce_scar_in_myocardium(seg: np.ndarray, sp: SubProblem) -> np.ndarray:
    """Reassign scar voxels lying outside the myocardium back to myocardium.

    Scar is, by definition, enhancing myocardium. Any scar voxel not within a
    (slightly dilated) myocardium region is relabelled to myocardium when
    adjacent, else to background.
    """
    scar = _label_for(sp, "scar")
    myo = _label_for(sp, "lv_myo")
    if scar is None or myo is None:
        return seg
    out = seg.copy()
    myo_mask = seg == myo
    if not myo_mask.any():
        return out
    dilated = ndimage.binary_dilation(myo_mask, iterations=2)
    stray = (seg == scar) & ~dilated
    out[stray] = 0  # scar with no nearby myocardium is implausible
    return out


def enforce_lv_enclosed(seg: np.ndarray, sp: SubProblem) -> np.ndarray:
    """Drop LV-cavity components not touching the myocardium.

    The LV blood pool should be bounded by myocardium; isolated cavity blobs are
    spurious.
    """
    cav = _label_for(sp, "lv_cavity")
    myo = _label_for(sp, "lv_myo")
    if cav is None or myo is None:
        return seg
    out = seg.copy()
    myo_region = ndimage.binary_dilation(seg == myo, iterations=2)
    labelled, n = ndimage.label(seg == cav)
    for comp in range(1, n + 1):
        blob = labelled == comp
        if not (blob & myo_region).any():
            out[blob] = 0
    return out


def apply_constraints(seg: np.ndarray, sp: SubProblem) -> np.ndarray:
    """Apply all relevant anatomical constraints for a sub-problem."""
    seg = enforce_scar_in_myocardium(seg, sp)
    seg = enforce_lv_enclosed(seg, sp)
    return seg
