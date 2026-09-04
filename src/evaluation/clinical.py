"""Clinical quantification: LVEF (CINE) and scar burden (LGE)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from src.data.registry import SubProblem

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LVEFResult:
    """Left-ventricular ejection-fraction result."""

    edv_ml: float
    esv_ml: float
    lvef_percent: float
    ed_frame: int
    es_frame: int


def _label_for(sp: SubProblem, structure: str) -> int | None:
    for idx, name in sp.labels.items():
        if name == structure:
            return idx
    return None


def compute_lvef(
    seg_4d: np.ndarray, voxel_volume_ml: float, lv_cavity_label: int
) -> LVEFResult:
    """Compute LVEF from a ``(T, X, Y, Z)`` LV-cavity segmentation.

    EDV = max cavity volume across phases, ESV = min; LVEF = (EDV-ESV)/EDV·100.

    Args:
        seg_4d: Label sequence over the cardiac cycle.
        voxel_volume_ml: Volume of one voxel in millilitres.
        lv_cavity_label: Integer label of the LV blood pool.

    Returns:
        An :class:`LVEFResult`.
    """
    if seg_4d.ndim != 4:
        raise ValueError("compute_lvef expects a 4D (T, X, Y, Z) array")
    volumes = np.array(
        [(seg_4d[t] == lv_cavity_label).sum() * voxel_volume_ml
         for t in range(seg_4d.shape[0])]
    )
    ed = int(np.argmax(volumes))
    es = int(np.argmin(volumes))
    edv, esv = float(volumes[ed]), float(volumes[es])
    lvef = (edv - esv) / edv * 100.0 if edv > 0 else 0.0
    return LVEFResult(edv, esv, lvef, ed, es)


@dataclass(frozen=True)
class ScarResult:
    """Scar quantification result."""

    scar_volume_ml: float
    myo_volume_ml: float
    scar_percent_of_myo: float


def compute_scar_burden(
    seg: np.ndarray, voxel_volume_ml: float, sp: SubProblem
) -> ScarResult | None:
    """Compute scar volume and its fraction of the myocardium.

    Myocardium volume includes scar voxels (scar is enhancing myocardium).
    Returns None for sub-problems without a scar label.
    """
    scar = _label_for(sp, "scar")
    myo = _label_for(sp, "lv_myo")
    if scar is None or myo is None:
        return None
    scar_vox = int((seg == scar).sum())
    myo_vox = int(((seg == myo) | (seg == scar)).sum())
    scar_ml = scar_vox * voxel_volume_ml
    myo_ml = myo_vox * voxel_volume_ml
    pct = (scar_ml / myo_ml * 100.0) if myo_ml > 0 else 0.0
    return ScarResult(scar_ml, myo_ml, pct)
