"""Segmentation metrics: Dice, 95th-percentile Hausdorff, and ASSD.

All functions operate on integer label arrays and a specific label value, so
they apply uniformly across sub-problems with different label maps.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)


def dice_score(pred: np.ndarray, gt: np.ndarray, label: int) -> float:
    """Dice coefficient for one label.

    Returns 1.0 when both masks are empty (label absent in both), 0.0 when only
    one is empty.
    """
    p = pred == label
    g = gt == label
    p_sum, g_sum = p.sum(), g.sum()
    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0
    inter = np.logical_and(p, g).sum()
    return float(2.0 * inter / (p_sum + g_sum))


def _surface_distances(
    mask_a: np.ndarray, mask_b: np.ndarray, spacing: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric surface distances (mm) between two boolean masks.

    Uses the Euclidean distance transform of each mask's complement, sampled at
    the other mask's surface voxels.
    """
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    sp = tuple(float(s) for s in spacing)
    # Surfaces: voxels in the mask with at least one non-mask neighbour.
    a_surf = a & ~ndimage.binary_erosion(a)
    b_surf = b & ~ndimage.binary_erosion(b)
    dt_b = ndimage.distance_transform_edt(~b, sampling=sp)
    dt_a = ndimage.distance_transform_edt(~a, sampling=sp)
    d_ab = dt_b[a_surf]
    d_ba = dt_a[b_surf]
    return d_ab, d_ba


def hausdorff(
    pred: np.ndarray,
    gt: np.ndarray,
    label: int,
    spacing: tuple[float, ...] = (1, 1, 1),
    percentile: float = 95.0,
) -> float:
    """Symmetric Hausdorff distance (mm) for one label at a given percentile.

    Args:
        percentile: 95 gives the commonly reported HD95; 100 gives the true
            maximum, which is what the CMR-MULTI scorer uses. The two differ
            substantially when a prediction contains a distant false-positive
            island, since the maximum is set by the single worst voxel.
    """
    p, g = pred == label, gt == label
    if not p.any() or not g.any():
        return float("nan")
    d_ab, d_ba = _surface_distances(p, g, spacing)
    if d_ab.size == 0 or d_ba.size == 0:
        return float("nan")
    return float(max(np.percentile(d_ab, percentile), np.percentile(d_ba, percentile)))


def hausdorff_95(
    pred: np.ndarray, gt: np.ndarray, label: int, spacing: tuple[float, ...] = (1, 1, 1)
) -> float:
    """95th-percentile symmetric Hausdorff distance (mm) for one label."""
    return hausdorff(pred, gt, label, spacing, percentile=95.0)


def assd(
    pred: np.ndarray, gt: np.ndarray, label: int, spacing: tuple[float, ...] = (1, 1, 1)
) -> float:
    """Average symmetric surface distance (mm) for one label."""
    p, g = pred == label, gt == label
    if not p.any() or not g.any():
        return float("nan")
    d_ab, d_ba = _surface_distances(p, g, spacing)
    if d_ab.size == 0 or d_ba.size == 0:
        return float("nan")
    return float((d_ab.sum() + d_ba.sum()) / (d_ab.size + d_ba.size))


def evaluate_case(
    pred: np.ndarray,
    gt: np.ndarray,
    labels: dict[int, str],
    spacing: tuple[float, ...] = (1, 1, 1),
    hd_percentile: float = 95.0,
) -> dict[str, dict[str, float]]:
    """Compute Dice, Hausdorff and ASSD for every foreground label of one case.

    Args:
        hd_percentile: Percentile for the Hausdorff distance. The default 95 is
            the commonly reported HD95. Pass 100 to reproduce the CMR-MULTI
            leaderboard, whose scorer uses the true maximum; the two differ by
            several millimetres on this data, so a local score is only
            comparable to the leaderboard at 100.

    Returns:
        ``{structure_name: {"dice":, "hd95":, "assd":}}``. The ``hd95`` key is
        retained for backward compatibility whatever percentile is requested.
    """
    out: dict[str, dict[str, float]] = {}
    for label, name in labels.items():
        if label == 0:
            continue
        out[name] = {
            "dice": dice_score(pred, gt, label),
            "hd95": hausdorff(pred, gt, label, spacing, percentile=hd_percentile),
            "assd": assd(pred, gt, label, spacing),
        }
    return out
