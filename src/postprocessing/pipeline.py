"""Post-processing orchestration applied after inference.

Order matters: connected-component clean-up first (remove noise), then
anatomical constraints, then signal-based scar refinement for LGE. Temporal
smoothing is applied separately for 4D CINE sequences via :func:`apply_temporal`.
"""
from __future__ import annotations

import logging

import numpy as np

from src.data.registry import SubProblem
from src.postprocessing import anatomical, connected_components, scar_refinement, temporal

logger = logging.getLogger(__name__)

# Structures for which only the single largest component is anatomically valid.
_SINGLE_COMPONENT = {"lv_cavity", "lv_myo", "rv_cavity", "la", "ra", "right_atrium"}


def _largest_only_labels(sp: SubProblem) -> list[int]:
    return [idx for idx, name in sp.labels.items() if name in _SINGLE_COMPONENT]


def apply_all(
    seg: np.ndarray,
    sp: SubProblem,
    image: np.ndarray | None = None,
    spacing: tuple[float, ...] | None = None,
    *,
    min_component_size: int = 50,
    scar_n_std: float = 5.0,
    scar_method: str = "5SD",
    scar_closing_radius: int = 1,
) -> np.ndarray:
    """Run the full per-volume post-processing chain for a sub-problem.

    Args:
        seg: Predicted integer label map.
        sp: Sub-problem definition (drives which constraints apply).
        image: Optional intensity volume (required for scar refinement).
        spacing: Optional voxel spacing (unused here; accepted for call symmetry).
        min_component_size: Fragment-removal threshold in voxels.
        scar_n_std: SD multiplier for signal-based scar.
        scar_method: ``"5SD"`` or ``"FWHM"``.
        scar_closing_radius: Morphological closing radius for refined scar.

    Returns:
        Post-processed label map.
    """
    # Preserve the model's raw scar prediction. Validation on ground-truth LGE
    # showed the cleanup steps destroy scar: small-fragment removal deletes patchy
    # scar, the scar-in-myocardium constraint wipes out transmural infarcts (scar
    # replaces the muscle wall, so there is little myo to dilate from), and 5-SD
    # signal refinement removes 68-96% of true scar at every threshold. So we clean
    # only the structural labels (LV/myo/RV) and restore raw scar untouched.
    scar_idx = next((idx for idx, name in sp.labels.items() if name == "scar"), None)
    scar_mask = (seg == scar_idx) if scar_idx is not None else None

    fg = [idx for idx in sp.labels if idx != 0 and idx != scar_idx]
    seg = connected_components.cleanup_labels(
        seg, fg, min_size=min_component_size, largest_only=_largest_only_labels(sp),
    )
    seg = anatomical.apply_constraints(seg, sp)

    if scar_mask is not None:
        # Restore raw scar exactly as predicted (overrides any scar the structural
        # cleanup/constraints may have touched). Signal-based refinement is disabled.
        seg[scar_mask] = scar_idx
    return seg


def apply_temporal(
    seg_4d: np.ndarray, sp: SubProblem, window: int = 3, threshold: float = 2.0,
) -> np.ndarray:
    """Temporal smoothing for a ``(T, X, Y, Z)`` CINE label sequence."""
    fg = [idx for idx in sp.labels if idx != 0]
    return temporal.temporal_smooth(seg_4d, fg, window=window, threshold=threshold)


def from_config(cfg_postprocessing: dict) -> dict:
    """Extract post-processing kwargs from the config ``postprocessing`` section."""
    scar = cfg_postprocessing.get("scar_refinement", {})
    return {
        "min_component_size": int(cfg_postprocessing.get("min_component_size", 50)),
        "scar_n_std": float(scar.get("n_std", 5.0)),
        "scar_method": str(scar.get("method", "5SD")),
        "scar_closing_radius": int(scar.get("morph_closing_radius", 1)),
    }
