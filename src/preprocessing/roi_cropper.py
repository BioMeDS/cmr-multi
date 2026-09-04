"""Cardiac ROI detection and cropping (Stage 1).

A lightweight, training-free ROI finder: the heart sits near the image centre
and is high-variance across the volume. We estimate a bounding box from the
temporal/spatial intensity variance, dilate it with a margin, and crop. This
reduces the field of view before segmentation and speeds up inference.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BoundingBox:
    """An inclusive-exclusive 3D bounding box in voxel coordinates."""

    mins: tuple[int, int, int]
    maxs: tuple[int, int, int]

    def slices(self) -> tuple[slice, slice, slice]:
        return tuple(slice(a, b) for a, b in zip(self.mins, self.maxs))  # type: ignore[return-value]

    def apply(self, array: np.ndarray) -> np.ndarray:
        return array[self.slices()]


def detect_roi(
    image: np.ndarray,
    margin: float = 0.15,
    var_percentile: float = 80.0,
) -> BoundingBox:
    """Estimate a cardiac ROI bounding box from intensity structure.

    Args:
        image: 3D image array.
        margin: Fractional margin added to each side of the detected box.
        var_percentile: Percentile of the smoothed magnitude used to threshold.

    Returns:
        A :class:`BoundingBox`. Falls back to the full volume on failure.
    """
    img = image.astype(np.float32)
    full = BoundingBox((0, 0, 0), tuple(img.shape))  # type: ignore[arg-type]
    try:
        smooth = ndimage.gaussian_filter(np.abs(img - img.mean()), sigma=2.0)
        thr = np.percentile(smooth, var_percentile)
        mask = smooth > thr
        if not mask.any():
            return full
        # Largest connected blob of high-activity voxels.
        labelled, n = ndimage.label(mask)
        if n > 1:
            sizes = ndimage.sum(np.ones_like(labelled), labelled, index=range(1, n + 1))
            mask = labelled == (int(np.argmax(sizes)) + 1)
        coords = np.argwhere(mask)
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0) + 1
        mins, maxs = _add_margin(mins, maxs, img.shape, margin)
        return BoundingBox(tuple(mins), tuple(maxs))  # type: ignore[arg-type]
    except Exception as exc:
        logger.warning("ROI detection failed (%s); using full volume.", exc)
        return full


def _add_margin(
    mins: np.ndarray, maxs: np.ndarray, shape: tuple[int, ...], margin: float
) -> tuple[np.ndarray, np.ndarray]:
    extent = maxs - mins
    pad = (extent * margin).astype(int)
    new_min = np.maximum(mins - pad, 0)
    new_max = np.minimum(maxs + pad, np.array(shape))
    return new_min, new_max


def crop_to_roi(image: np.ndarray, bbox: BoundingBox) -> np.ndarray:
    """Crop an array to a bounding box."""
    return bbox.apply(image)


def uncrop(cropped: np.ndarray, bbox: BoundingBox, full_shape: tuple[int, ...]) -> np.ndarray:
    """Place a cropped array back into a zero-filled volume of ``full_shape``."""
    out = np.zeros(full_shape, dtype=cropped.dtype)
    out[bbox.slices()] = cropped
    return out
