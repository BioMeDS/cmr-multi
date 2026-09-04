# ============================================================================
# common/cine_infer.py
#
# Purpose:
#   CINE inference helpers for the Docker entrypoint. CINE files pack slice x
#   phase into axis 2 (verified milestone 1). To predict and return a mask with
#   the SAME geometry as the input, we:
#     1) explode each CINE case into per-phase 3D stacks (H,W,S) [corrected slice
#        spacing] written as nnU-Net inputs, recording a manifest;
#     2) run one nnU-Net prediction over the whole folder;
#     3) reassemble per-phase predicted stacks back into the packed (H,W,S*T)
#        volume and save with the ORIGINAL input affine.
#
# Inputs:   CINE image paths; a trained model (via common.nnunet_predict).
# Outputs:  predicted packed masks matching input geometry.
# Pipeline: milestone 7 (docker). Reuses common.cine_temporal decode.
# ============================================================================
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np

from .io import load_label, load_volume, save_nifti
from .cine_temporal import decode_cine


@dataclass
class CineManifest:
    """Per-case decode info needed to reassemble predictions."""
    case: str
    n_slices: int
    n_phases: int
    orig_shape: tuple
    orig_affine: np.ndarray
    phase_affine: np.ndarray
    phases: List[int] = field(default_factory=list)


def _phases_for_stride(n_phases: int, stride: int) -> List[int]:
    """Phases to actually predict for a given temporal stride. stride=1 -> all
    phases (no subsampling). stride>1 keeps every k-th phase but ALWAYS includes
    the first and last frame (ED/ES extremes) so the reassembly interpolates
    inward only. Missing frames are filled from the nearest predicted phase in
    reassemble_cine_case, so the output still covers every input frame."""
    stride = max(1, int(stride))
    if stride == 1:
        return list(range(n_phases))
    kept = sorted(set(range(0, n_phases, stride)) | {0, n_phases - 1})
    return kept


def explode_cine_folder(image_paths: List[Path], tmp_in: Path,
                        stride: int = 1,
                        min_phases: int = 8, max_phase_fraction: float = 0.5
                        ) -> Dict[str, CineManifest]:
    """
    Explode every CINE image into per-phase 3D stacks under tmp_in (named
    <case>_ph##_0000.nii.gz). Returns {case: CineManifest}.

    With stride=1 (default) ALL phases are emitted so the reassembled output
    covers every input frame at full temporal fidelity. stride>1 emits only a
    temporal subset (see _phases_for_stride) to bound inference cost under a
    time budget; the skipped frames are filled from the nearest predicted phase
    at reassembly. The manifest records n_phases (full) AND the emitted `phases`.
    """
    tmp_in = Path(tmp_in)
    tmp_in.mkdir(parents=True, exist_ok=True)
    manifests: Dict[str, CineManifest] = {}
    for ip in image_paths:
        case = re.sub(r"\.nii(\.gz)?$", "", ip.name)
        img = load_volume(ip, dtype=np.float32)
        dec = decode_cine(img.data, min_phases=min_phases, max_phase_fraction=max_phase_fraction)
        img4 = dec.reshape(img.data)                        # (H,W,S,T)
        paff = img.affine.copy().astype(np.float64)
        paff[:3, 2] = paff[:3, 2] * dec.n_phases            # corrected slice spacing
        phases = _phases_for_stride(dec.n_phases, stride)
        for p in phases:
            save_nifti(img4[:, :, :, p].astype(np.float32), paff,
                       tmp_in / f"{case}_ph{p:02d}_0000.nii.gz")
        manifests[case] = CineManifest(case, dec.n_slices, dec.n_phases, img.shape,
                                       img.affine.copy(), paff, phases)
    return manifests


def _nearest_predicted(p: int, predicted: List[int]) -> int:
    """Nearest phase index in `predicted` to p (ties -> lower index)."""
    return min(predicted, key=lambda q: (abs(q - p), q))


def reassemble_cine_case(pred_dir: Path, manifest: CineManifest, out_path: Path) -> np.ndarray:
    """
    Reassemble per-phase predicted stacks (pred_dir/<case>_ph##.nii.gz) into the
    packed (H,W,S*T) volume (slice-major) and save with the ORIGINAL input affine.

    Only the phases in manifest.phases were predicted (== all phases when stride=1).
    Any phase NOT predicted (temporal subsampling under a time budget) is filled
    from its nearest predicted phase, so every input frame is labelled.
    """
    H, W, n = manifest.orig_shape
    pred_dir = Path(pred_dir)
    # Load the phases we actually predicted.
    slabs: Dict[int, np.ndarray] = {}
    for p in manifest.phases:
        fp = pred_dir / f"{manifest.case}_ph{p:02d}.nii.gz"
        if fp.exists():
            slabs[p] = load_label(fp).data.astype(np.uint8)
    available = sorted(slabs.keys())
    packed4 = np.zeros((H, W, manifest.n_slices, manifest.n_phases), dtype=np.uint8)
    if available:
        for p in range(manifest.n_phases):
            src = p if p in slabs else _nearest_predicted(p, available)
            packed4[:, :, :, p] = slabs[src]
    packed = packed4.reshape(H, W, n)                       # slice-major back to (H,W,S*T)
    save_nifti(packed, manifest.orig_affine, out_path, dtype=np.uint8)
    return packed
