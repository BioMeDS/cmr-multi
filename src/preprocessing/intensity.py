"""Intensity normalisation and (optional) N4 bias-field correction.

nnU-Net performs its own normalisation during preprocessing, so these helpers
are primarily for the standalone inference path (Docker) and for experimentation
outside the framework.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def zscore_normalize(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    clip_percentiles: tuple[float, float] | None = (0.5, 99.5),
) -> np.ndarray:
    """Z-score normalise an image, optionally within a foreground mask.

    Args:
        image: Input intensity array.
        mask: Optional boolean mask; statistics computed over True voxels only.
        clip_percentiles: Optional (low, high) percentile clip before scaling.

    Returns:
        Float32 normalised image with zero mean / unit std.
    """
    img = image.astype(np.float32)
    values = img[mask.astype(bool)] if mask is not None else img
    if clip_percentiles is not None and values.size:
        lo, hi = np.percentile(values, clip_percentiles)
        img = np.clip(img, lo, hi)
        values = np.clip(values, lo, hi)
    mean = float(values.mean()) if values.size else 0.0
    std = float(values.std()) if values.size else 1.0
    if std < 1e-8:
        std = 1.0
    return (img - mean) / std


def n4_bias_correction(image: np.ndarray, spacing: tuple[float, ...] | None = None) -> np.ndarray:
    """Apply N4 bias-field correction using SimpleITK if available.

    Falls back to returning the input unchanged (with a warning) when SimpleITK
    is not installed, so the pipeline degrades gracefully.

    Args:
        image: Input intensity array.
        spacing: Optional voxel spacing to set on the SimpleITK image.

    Returns:
        Bias-corrected image (or the original if SimpleITK is unavailable).
    """
    try:
        import SimpleITK as sitk
    except ImportError:
        logger.warning("SimpleITK not available; skipping N4 bias correction.")
        return image.astype(np.float32)

    itk = sitk.GetImageFromArray(image.astype(np.float32))
    if spacing is not None:
        itk.SetSpacing([float(s) for s in spacing[::-1]])  # sitk is z,y,x
    mask = sitk.OtsuThreshold(itk, 0, 1, 200)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrected = corrector.Execute(itk, mask)
    return sitk.GetArrayFromImage(corrected).astype(np.float32)
