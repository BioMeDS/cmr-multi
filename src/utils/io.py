"""NIfTI read/write helpers built on nibabel.

All array conventions follow nibabel: ``get_fdata``/``dataobj`` return arrays in
voxel order matching the on-disk axes. We preserve affine and header so spacing
and orientation survive round-trips.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)


def load_nifti(path: str | Path) -> nib.Nifti1Image:
    """Load a NIfTI image object (lazy data access)."""
    return nib.load(str(path))


def load_array(path: str | Path, dtype: type | None = None) -> np.ndarray:
    """Load NIfTI voxel data as a numpy array.

    Args:
        path: Path to a ``.nii`` / ``.nii.gz`` file.
        dtype: Optional dtype to cast to (e.g. ``np.int16`` for labels).

    Returns:
        The voxel array.
    """
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj)
    if dtype is not None:
        arr = arr.astype(dtype)
    return arr


def get_spacing(img: nib.Nifti1Image) -> tuple[float, ...]:
    """Return voxel spacing (mm) from the image header zooms."""
    return tuple(float(z) for z in img.header.get_zooms())


def voxel_volume_ml(img: nib.Nifti1Image) -> float:
    """Voxel volume in millilitres (assumes header zooms are in mm)."""
    zooms = img.header.get_zooms()[:3]
    mm3 = float(np.prod(zooms))
    return mm3 / 1000.0  # 1 mL = 1000 mm^3


def save_nifti(
    array: np.ndarray,
    path: str | Path,
    reference: nib.Nifti1Image | None = None,
    affine: np.ndarray | None = None,
) -> None:
    """Save an array as NIfTI, copying geometry from a reference when given.

    Args:
        array: Voxel data to write.
        path: Output path (parent dirs created automatically).
        reference: Image whose affine/header is copied to preserve geometry.
        affine: Explicit affine; used when ``reference`` is None.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if reference is not None:
        out = nib.Nifti1Image(array, reference.affine, reference.header)
        out.set_data_dtype(array.dtype)
    else:
        out = nib.Nifti1Image(array, affine if affine is not None else np.eye(4))
    nib.save(out, str(path))


def load_json(path: str | Path) -> Any:
    """Load a JSON file (UTF-8)."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    """Save an object as JSON (UTF-8, non-ASCII preserved)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=indent, ensure_ascii=False)
