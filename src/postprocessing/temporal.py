"""Temporal smoothing for 4D CINE segmentations.

Operates on a sequence of 3D label maps (one per cardiac phase). Per-structure
volumes are expected to vary smoothly over the cycle; frames whose volume is an
outlier are flagged and replaced by interpolation from their neighbours.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.signal import medfilt

logger = logging.getLogger(__name__)


def structure_volumes(seg_4d: np.ndarray, label: int) -> np.ndarray:
    """Voxel count of ``label`` per timepoint for a ``(T, X, Y, Z)`` sequence."""
    return np.array([(seg_4d[t] == label).sum() for t in range(seg_4d.shape[0])])


def _odd(window: int) -> int:
    return window if window % 2 == 1 else window + 1


def smooth_volume_curve(volumes: np.ndarray, window: int) -> np.ndarray:
    """Median-filter a 1D volume curve (window forced odd)."""
    if len(volumes) < 3:
        return volumes
    return medfilt(volumes.astype(float), kernel_size=_odd(min(window, len(volumes))))


def flag_outliers(volumes: np.ndarray, threshold: float) -> np.ndarray:
    """Boolean mask of timepoints whose volume is a z-score outlier."""
    v = volumes.astype(float)
    mu, sd = v.mean(), v.std()
    if sd < 1e-8:
        return np.zeros_like(v, dtype=bool)
    return np.abs(v - mu) / sd > threshold


def interpolate_frames(seg_4d: np.ndarray, outlier_mask: np.ndarray) -> np.ndarray:
    """Replace flagged frames with their nearest non-flagged neighbour.

    A nearest-neighbour copy keeps labels integer-valued (no blending of classes).
    """
    out = seg_4d.copy()
    good = np.where(~outlier_mask)[0]
    if good.size == 0:
        return out
    for t in np.where(outlier_mask)[0]:
        nearest = good[np.argmin(np.abs(good - t))]
        out[t] = seg_4d[nearest]
    return out


def temporal_smooth(
    seg_4d: np.ndarray,
    foreground_labels: list[int],
    window: int = 3,
    threshold: float = 2.0,
) -> np.ndarray:
    """Smooth a ``(T, X, Y, Z)`` label sequence by flagging volume outliers.

    A frame is replaced if any structure's volume is an outlier relative to the
    median-smoothed curve.
    """
    if seg_4d.ndim != 4 or seg_4d.shape[0] < 3:
        return seg_4d
    combined = np.zeros(seg_4d.shape[0], dtype=bool)
    for label in foreground_labels:
        vols = structure_volumes(seg_4d, label)
        residual = vols.astype(float) - smooth_volume_curve(vols, window)
        combined |= flag_outliers(residual, threshold)
    if combined.any():
        logger.info("Temporal smoothing: replacing %d outlier frame(s).", int(combined.sum()))
    return interpolate_frames(seg_4d, combined)
