# ============================================================================
# common/nnunet_convert.py
#
# Purpose:
#   Build nnU-Net v2 raw datasets from the CMR-MULTI data. Handles:
#     * label harmonization (§5 remap incl. CINE-SAX swap, RAS->LA),
#     * CINE slice x phase decode -> per-phase 3D stacks with CORRECTED slice
#       spacing (header axis-2 spacing x T; verified milestone 1), or a 2D-frame
#       fallback for SAX ablation,
#     * plain pass-through for LGE (already well-formed 3D / thin stacks),
#     * dataset.json + structures.json + case->patient map for leakage-free folds.
#
#   Geometry is always preserved/repaired via the affine; physical spacing is
#   never thrown away (spec §4.2).
#
# Inputs:   Config + a dataset name (resolved from config.datasets).
# Outputs:  nnUNet_raw/<DatasetXXX_Name>/{imagesTr,labelsTr,dataset.json,
#           structures.json,case_to_patient.json}.
# Pipeline: called by task1_cine/convert_to_nnunet.py and task2_lge/...
# ============================================================================
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .config import Config
from .io import load_label, load_volume, save_nifti
from .label_harmonization import get_label_map, remap_to_network
from .cine_temporal import decode_cine, select_phase_indices

import pandas as pd


# ----------------------------------------------------------------------------
# xlsx pairing
# ----------------------------------------------------------------------------
def read_pairs(cfg: Config, dataset: str) -> List[Tuple[int, Path, Path]]:
    """
    Return [(patient_id, image_path, anno_path), ...] for a dataset, read from
    the relevant xlsx sheet (image/anno pairing is by the xlsx, not name guesses).
    """
    spec = cfg.datasets[dataset]
    seq, view = spec["sequence"], spec["view"]
    sheet = view.split("_")[0]                       # SAX_TR -> SAX
    xlsx = cfg.xlsx_path(seq)
    df = pd.read_excel(xlsx, sheet_name=sheet)
    id_col = "patient_id" if "patient_id" in df.columns else df.columns[0]  # LGE uses '编号'
    pairs = []
    for _, r in df.iterrows():
        pairs.append((int(r[id_col]), cfg.data_root / r["image_path"],
                      cfg.data_root / r["anno_path"]))
    return pairs


def _corrected_phase_affine(affine: np.ndarray, T: int) -> np.ndarray:
    """Scale the axis-2 column by T so a per-phase stack gets the true slice spacing."""
    a = affine.copy().astype(np.float64)
    a[:3, 2] = a[:3, 2] * T
    return a


def _frame_affine_2d(affine: np.ndarray) -> np.ndarray:
    """Affine for a single (H,W,1) frame: keep in-plane, force a large slice spacing."""
    a = affine.copy().astype(np.float64)
    col = a[:3, 2]
    norm = np.linalg.norm(col) or 1.0
    a[:3, 2] = col / norm * 999.0   # unambiguous out-of-plane axis for nnU-Net 2D
    return a


# ----------------------------------------------------------------------------
# Per-case emitters
# ----------------------------------------------------------------------------
def _emit_plain(img_path: Path, anno_path: Path, case: str, lm, images_dir: Path,
                labels_dir: Path, channel: str = "0000") -> None:
    """LGE / well-formed 3D: remap labels, write image + label unchanged geometry."""
    img = load_volume(img_path, dtype=np.float32)
    lab = load_label(anno_path)
    net = remap_to_network(lab.data, lm, strict=False)
    save_nifti(img.data.astype(np.float32), img.affine, images_dir / f"{case}_{channel}.nii.gz")
    save_nifti(net, lab.affine, labels_dir / f"{case}.nii.gz", dtype=np.uint8)


def _emit_cine_phase_stacks(img_path: Path, anno_path: Path, case_base: str, lm,
                            images_dir: Path, labels_dir: Path, cfg: Config,
                            channel: str = "0000") -> List[str]:
    """CINE per-phase 3D stacks (H,W,S). Returns emitted case ids."""
    ct = cfg.get("cine_temporal", default={})
    img = load_volume(img_path, dtype=np.float32)
    lab = load_label(anno_path)
    dec = decode_cine(img.data, min_phases=ct.get("min_phases", 8),
                      max_phase_fraction=ct.get("max_phase_fraction", 0.5))
    img4 = dec.reshape(img.data)          # (H,W,S,T)
    lab4 = dec.reshape(lab.data)
    aff = _corrected_phase_affine(img.affine, dec.n_phases)
    phases = select_phase_indices(dec.n_phases,
                                  mode=str(ct.get("phases_per_case", "n_uniform")),
                                  n_uniform=int(ct.get("n_uniform_phases", 3)))
    emitted = []
    for p in phases:
        case = f"{case_base}_ph{p:02d}"
        net = remap_to_network(lab4[:, :, :, p], lm, strict=False)
        save_nifti(img4[:, :, :, p].astype(np.float32), aff, images_dir / f"{case}_{channel}.nii.gz")
        save_nifti(net, aff, labels_dir / f"{case}.nii.gz", dtype=np.uint8)
        emitted.append(case)
    return emitted


def _emit_cine_2d_frames(img_path: Path, anno_path: Path, case_base: str, lm,
                         images_dir: Path, labels_dir: Path, cfg: Config,
                         channel: str = "0000") -> List[str]:
    """SAX 2D-fallback: emit selected single frames as (H,W,1). Returns case ids."""
    ct = cfg.get("cine_temporal", default={})
    img = load_volume(img_path, dtype=np.float32)
    lab = load_label(anno_path)
    dec = decode_cine(img.data, min_phases=ct.get("min_phases", 8),
                      max_phase_fraction=ct.get("max_phase_fraction", 0.5))
    img4, lab4 = dec.reshape(img.data), dec.reshape(lab.data)
    aff = _frame_affine_2d(img.affine)
    phases = select_phase_indices(dec.n_phases,
                                  mode=str(ct.get("phases_per_case", "n_uniform")),
                                  n_uniform=int(ct.get("n_uniform_phases", 3)))
    emitted = []
    mid = dec.n_slices // 2                       # representative mid-ventricular slice
    for p in phases:
        case = f"{case_base}_s{mid:02d}_ph{p:02d}"
        frame_img = img4[:, :, mid, p][:, :, None]
        frame_lab = remap_to_network(lab4[:, :, mid, p][:, :, None], lm, strict=False)
        save_nifti(frame_img.astype(np.float32), aff, images_dir / f"{case}_{channel}.nii.gz")
        save_nifti(frame_lab, aff, labels_dir / f"{case}.nii.gz", dtype=np.uint8)
        emitted.append(case)
    return emitted


# ----------------------------------------------------------------------------
# Top-level conversion
# ----------------------------------------------------------------------------
def convert_dataset(cfg: Config, dataset: str, limit: int | None = None,
                    verbose: bool = True) -> Dict:
    """
    Convert one nnU-Net dataset end-to-end. `limit` (cases) is for smoke tests.
    Returns a summary dict and writes case_to_patient.json + structures.json.
    """
    from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json

    spec = cfg.datasets[dataset]
    seq = spec["sequence"]
    is_cine = (seq == "CINE")
    sax_mode = str(cfg.get("cine_temporal", "sax_mode", default="per_phase_3d"))
    channel_name = str(cfg.get("conversion", "channel_name", default="MRI"))

    lm = get_label_map(cfg, dataset)
    out = cfg.nnunet_raw / dataset
    images_dir, labels_dir = out / "imagesTr", out / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    pairs = read_pairs(cfg, dataset)
    if limit:
        pairs = pairs[:limit]

    case_to_patient: Dict[str, int] = {}
    for pid, ip, ap in pairs:
        base = re.sub(r"\.nii(\.gz)?$", "", ip.name)        # e.g. CINE_SAX_001
        if is_cine and sax_mode == "2d_frames" and spec["dim"] == "3d":
            cases = _emit_cine_2d_frames(ip, ap, base, lm, images_dir, labels_dir, cfg)
        elif is_cine:
            cases = _emit_cine_phase_stacks(ip, ap, base, lm, images_dir, labels_dir, cfg)
        else:
            _emit_plain(ip, ap, base, lm, images_dir, labels_dir)
            cases = [base]
        for c in cases:
            case_to_patient[c] = pid
        if verbose:
            print(f"  {base}: {len(cases)} case(s)")

    # structures.json (network index -> canonical name) + case map.
    (out / "structures.json").write_text(json.dumps(lm.structures_json(), indent=2))
    (out / "case_to_patient.json").write_text(json.dumps(case_to_patient, indent=2))

    # nnU-Net dataset.json. labels: name -> network index (background=0).
    labels = {name: idx for idx, name in lm.network_labels.items()}
    generate_dataset_json(
        str(out),
        channel_names={0: channel_name},
        labels=labels,
        num_training_cases=len(case_to_patient),
        file_ending=str(cfg.get("conversion", "file_ending", default=".nii.gz")),
        dataset_name=dataset,
        description=f"CMR-MULTI {dataset} (auto-converted; see structures.json)",
    )

    summary = {"dataset": dataset, "n_patients": len(pairs),
               "n_cases": len(case_to_patient), "labels": labels,
               "cine_mode": (sax_mode if is_cine else "plain")}
    if verbose:
        print(f"[done] {dataset}: {summary['n_patients']} patients -> "
              f"{summary['n_cases']} cases ({summary['cine_mode']})")
    return summary
