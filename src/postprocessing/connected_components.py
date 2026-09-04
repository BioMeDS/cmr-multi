"""Connected-component clean-up of label maps."""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Return a boolean mask containing only its largest connected component."""
    mask = mask.astype(bool)
    if not mask.any():
        return mask
    labelled, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(np.ones_like(labelled), labelled, index=range(1, n + 1))
    largest = int(np.argmax(sizes)) + 1
    return labelled == largest


def remove_small_fragments(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Drop connected components smaller than ``min_size`` voxels."""
    mask = mask.astype(bool)
    if not mask.any():
        return mask
    labelled, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(np.ones_like(labelled), labelled, index=range(1, n + 1))
    keep = {i + 1 for i, s in enumerate(sizes) if s >= min_size}
    return np.isin(labelled, list(keep)) if keep else np.zeros_like(mask)


def cleanup_labels(
    segmentation: np.ndarray,
    foreground_labels: list[int],
    min_size: int,
    largest_only: list[int] | None = None,
) -> np.ndarray:
    """Apply fragment removal (and optional largest-CC) per foreground label.

    Args:
        segmentation: Integer label map.
        foreground_labels: Labels to clean (background untouched).
        min_size: Minimum component size in voxels.
        largest_only: Labels for which only the single largest component is kept.

    Returns:
        Cleaned label map (background fills removed voxels).
    """
    out = segmentation.copy()
    largest_only = largest_only or []
    for label in foreground_labels:
        mask = segmentation == label
        if not mask.any():
            continue
        cleaned = keep_largest_component(mask) if label in largest_only \
            else remove_small_fragments(mask, min_size)
        removed = mask & ~cleaned
        out[removed] = 0
    return out
