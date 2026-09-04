# ============================================================================
# common/io.py
#
# Purpose:
#   NIfTI input/output that ALWAYS preserves the affine + voxel spacing. Every
#   read returns the data together with its affine and spacing so downstream
#   clinical-metric code can compute physical volumes (mm^3) from the affine —
#   never from voxel counts on a resampled grid (see spec §4.2, §8).
#
# Inputs:   .nii.gz paths.
# Outputs:  numpy arrays + affine + spacing; write back with identical geometry.
# Pipeline: used by inspection, conversion, post-processing, and evaluation.
#
# Convention:
#   We keep nibabel's native array axis order (i, j, k[, t]) and the 4x4 affine.
#   Voxel spacing is derived from the affine (column norms) so it is correct
#   even for oblique acquisitions, and matches the NIfTI header pixdim.
# ============================================================================
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import nibabel as nib
import numpy as np


@dataclass
class Volume:
    """A loaded NIfTI volume with everything needed to write it back unchanged."""

    data: np.ndarray            # raw array (i, j, k) or (i, j, k, t)
    affine: np.ndarray          # 4x4 voxel->world matrix
    header: nib.Nifti1Header    # original header (preserves dtype, codes, etc.)
    path: Path

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self.data.shape)

    @property
    def spacing(self) -> Tuple[float, ...]:
        """Physical voxel spacing (mm) for the spatial axes, derived from the affine."""
        return spacing_from_affine(self.affine, n_spatial=min(3, self.data.ndim))

    @property
    def voxel_volume_mm3(self) -> float:
        """Volume of a single voxel in mm^3 (product of the 3 spatial spacings)."""
        sp = spacing_from_affine(self.affine, n_spatial=3)
        return float(np.prod(sp))


def spacing_from_affine(affine: np.ndarray, n_spatial: int = 3) -> Tuple[float, ...]:
    """
    Voxel spacing (mm) = L2 norm of each of the first three affine columns.
    Robust to oblique/rotated affines. Returns up to `n_spatial` values.
    """
    sp = np.linalg.norm(affine[:3, :3], axis=0)
    return tuple(float(x) for x in sp[:n_spatial])


def load_volume(path: str | Path, dtype: np.dtype | None = None) -> Volume:
    """
    Load a NIfTI file, preserving affine + header.

    Args:
        path:  path to .nii / .nii.gz.
        dtype: optional cast for the returned array (e.g. np.float32 for images,
               np.uint8 for labels). The header dtype is left untouched so the
               original geometry/encoding is preserved on write-back.
    """
    path = Path(path)
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)   # avoids float upcast that get_fdata() forces
    if dtype is not None:
        data = data.astype(dtype)
    return Volume(data=data, affine=img.affine.copy(), header=img.header.copy(), path=path)


def load_label(path: str | Path) -> Volume:
    """Load an annotation volume as integers (uint8/uint16 preserved as ints)."""
    vol = load_volume(path)
    # Labels are small non-negative integers; round defensively then cast.
    vol.data = np.rint(vol.data).astype(np.int16)
    return vol


def save_like(data: np.ndarray, reference: Volume, out_path: str | Path,
              dtype: np.dtype | None = None) -> None:
    """
    Save `data` using the affine + header geometry of `reference`. This is how
    predictions/post-processed masks are written so they overlay the input
    exactly (same affine -> same world coordinates).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if dtype is not None:
        data = data.astype(dtype)
    img = nib.Nifti1Image(data, affine=reference.affine, header=reference.header)
    if dtype is not None:
        img.set_data_dtype(dtype)
    nib.save(img, str(out_path))


def save_nifti(data: np.ndarray, affine: np.ndarray, out_path: str | Path,
               dtype: np.dtype | None = None) -> None:
    """Save `data` with an explicit affine (header synthesized from the affine)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if dtype is not None:
        data = data.astype(dtype)
    img = nib.Nifti1Image(data, affine=affine)
    if dtype is not None:
        img.set_data_dtype(dtype)
    nib.save(img, str(out_path))


def voxel_volume_ml(affine: np.ndarray) -> float:
    """Single-voxel volume in millilitres (1 mL = 1000 mm^3)."""
    sp = spacing_from_affine(affine, n_spatial=3)
    return float(np.prod(sp)) / 1000.0
