#!/usr/bin/env python3
# ============================================================================
# task2_lge/stage2_scar_cascade.py
#
# Purpose:
#   Scar-focused TWO-STAGE cascade for LGE SAX. Stage 1 (Dataset021) segments
#   LV/MYO/SCAR/RV. Stage 2 trains a FOCUSED scar model on crops around the
#   myocardium: we dilate the MYO mask, take its bounding box (+margin), crop
#   image + binarized scar label, and train a small nnU-Net there. At inference
#   the ROI comes from the stage-1 PREDICTED MYO; the stage-2 scar is pasted back
#   and merged into the stage-1 mask.
#
#   Geometry is preserved: cropping shifts the affine origin so world coordinates
#   are unchanged; paste-back uses the recorded bbox.
#
# Inputs:   build  -> LGE SAX raw data (GT MYO ROI, GT scar).
#           predict-> a full image + its stage-1 prediction + a trained scar model.
# Outputs:  build  -> nnUNet_raw/Dataset025_LGE_SCAR_ROI/ ; predict -> merged mask.
# Pipeline: milestone 5. ROI margin/dilation are documented in config.yaml.
#
# Usage:
#   python task2_lge/stage2_scar_cascade.py build
#   # then: plan+train Dataset025 with nnUNetTrainerCMRScar (task2_lge/train.py)
#   python task2_lge/stage2_scar_cascade.py predict --image I --stage1 S --out O
# ============================================================================
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config, Config                       # noqa: E402
from common.io import load_label, load_volume, save_nifti           # noqa: E402
from common.label_harmonization import get_label_map, remap_to_network  # noqa: E402
from common.nnunet_convert import read_pairs                        # noqa: E402

BBox = Tuple[slice, ...]


# ----------------------------------------------------------------------------
# ROI geometry
# ----------------------------------------------------------------------------
def myo_roi_bbox(label: np.ndarray, myo_idx: int, dilation_vox: int = 3,
                 margin_vox: int = 6) -> BBox | None:
    """Bounding box (slices) of the MYO mask, dilated + margin, clipped to volume."""
    myo = label == myo_idx
    if not myo.any():
        return None
    if dilation_vox > 0:
        myo = ndimage.binary_dilation(
            myo, ndimage.generate_binary_structure(label.ndim, 1), iterations=dilation_vox)
    coords = np.array(np.where(myo))
    lo = np.maximum(coords.min(axis=1) - margin_vox, 0)
    hi = np.minimum(coords.max(axis=1) + 1 + margin_vox, np.array(label.shape))
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def crop(arr: np.ndarray, bbox: BBox) -> np.ndarray:
    return arr[bbox]


def crop_affine(affine: np.ndarray, bbox: BBox) -> np.ndarray:
    """Shift the affine origin to the crop's start voxel (preserves world coords)."""
    start = np.array([s.start for s in bbox], dtype=np.float64)
    a = affine.copy().astype(np.float64)
    a[:3, 3] = affine[:3, :3] @ start + affine[:3, 3]
    return a


def paste(full_shape: Tuple[int, ...], crop_arr: np.ndarray, bbox: BBox) -> np.ndarray:
    """Place a cropped array back into a zero volume of full_shape at bbox."""
    out = np.zeros(full_shape, dtype=crop_arr.dtype)
    out[bbox] = crop_arr
    return out


# ----------------------------------------------------------------------------
# Stage-2 dataset builder (cropped scar ROIs)
# ----------------------------------------------------------------------------
def build_roi_dataset(cfg: Config, limit: int | None = None, verbose: bool = True) -> Dict:
    """Build Dataset025 from LGE SAX: MYO-ROI crops + binary scar labels."""
    from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json

    sc = cfg.get("scar_cascade", default={})
    ds = sc["dataset"]
    src = sc["source_dataset"]
    src_lm = get_label_map(cfg, src)                       # LGE SAX label map
    myo_idx = {v: k for k, v in src_lm.network_labels.items()}["MYO"]
    scar_lm = get_label_map(cfg, ds)                       # {3:SCAR}->{1}

    out = cfg.nnunet_raw / ds
    images_dir, labels_dir = out / "imagesTr", out / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    pairs = read_pairs(cfg, src)
    if limit:
        pairs = pairs[:limit]

    case_to_patient: Dict[str, int] = {}
    n_with_roi = 0
    for pid, ip, ap in pairs:
        base = re.sub(r"\.nii(\.gz)?$", "", ip.name)
        img = load_volume(ip, dtype=np.float32)
        lab = load_label(ap)
        net = remap_to_network(lab.data, src_lm, strict=False)   # stage-1 canonical labels
        bbox = myo_roi_bbox(net, myo_idx, sc.get("myo_dilation_vox", 3),
                            sc.get("roi_margin_vox", 6))
        if bbox is None:                                          # no MYO -> skip
            continue
        n_with_roi += 1
        img_c = crop(img.data, bbox).astype(np.float32)
        scar_c = remap_to_network(crop(lab.data, bbox), scar_lm, strict=False)  # binary scar
        aff = crop_affine(img.affine, bbox)
        save_nifti(img_c, aff, images_dir / f"{base}_0000.nii.gz")
        save_nifti(scar_c, aff, labels_dir / f"{base}.nii.gz", dtype=np.uint8)
        case_to_patient[base] = pid
        if verbose:
            print(f"  {base}: ROI {tuple((s.stop - s.start) for s in bbox)}")

    (out / "structures.json").write_text(json.dumps(scar_lm.structures_json(), indent=2))
    (out / "case_to_patient.json").write_text(json.dumps(case_to_patient, indent=2))
    generate_dataset_json(
        str(out), channel_names={0: cfg.get("conversion", "channel_name", default="MRI")},
        labels={name: idx for idx, name in scar_lm.network_labels.items()},
        num_training_cases=len(case_to_patient),
        file_ending=cfg.get("conversion", "file_ending", default=".nii.gz"),
        dataset_name=ds, description="LGE scar cascade ROI crops (binary scar).")
    summary = {"dataset": ds, "n_patients": len(pairs), "n_cases": len(case_to_patient),
               "n_with_myo_roi": n_with_roi}
    if verbose:
        print(f"[done] {ds}: {summary}")
    return summary


# ----------------------------------------------------------------------------
# Cascade inference
# ----------------------------------------------------------------------------
def predict_cascade(cfg: Config, image_path: Path, stage1_pred_path: Path, out_path: Path,
                    trainer: str | None = None, folds=(0, 1, 2, 3, 4), tta: bool = True,
                    device: str = "cuda", checkpoint: str = "checkpoint_final.pth") -> np.ndarray:
    """
    Run stage 2 on one case: ROI from stage-1 predicted MYO -> crop -> scar model
    -> paste back -> merge into stage-1. Returns the merged label array (also saved).
    """
    from common.nnunet_predict import predict_folder

    sc = cfg.get("scar_cascade", default={})
    ds = sc["dataset"]
    trainer = trainer or sc.get("trainer", "nnUNetTrainerCMRScar")
    s1_lm = get_label_map(cfg, sc["source_dataset"])
    name_to_idx = {v: k for k, v in s1_lm.network_labels.items()}
    myo_idx, scar_idx = name_to_idx["MYO"], name_to_idx["SCAR"]

    img = load_volume(image_path, dtype=np.float32)
    stage1 = load_label(stage1_pred_path).data
    bbox = myo_roi_bbox(stage1, myo_idx, sc.get("myo_dilation_vox", 3),
                        sc.get("roi_margin_vox", 6))

    merged = stage1.copy()
    merged[merged == scar_idx] = myo_idx          # scar lives in myo; reset stage-1 scar
    if bbox is not None:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "in").mkdir()
            stem = re.sub(r"\.nii(\.gz)?$", "", image_path.name)
            save_nifti(crop(img.data, bbox).astype(np.float32), crop_affine(img.affine, bbox),
                       td / "in" / f"{stem}_0000.nii.gz")
            predict_folder(cfg, ds, td / "in", td / "out", trainer=trainer, folds=folds,
                           tta=tta, device=device, checkpoint=checkpoint, configuration="3d_fullres")
            scar_crop = load_label(td / "out" / f"{stem}.nii.gz").data > 0
        scar_full = paste(stage1.shape, scar_crop, bbox)
        merged[(scar_full) & (merged == myo_idx)] = scar_idx     # scar confined to myo

    save_nifti(merged.astype(np.uint8), load_volume(stage1_pred_path).affine, out_path, dtype=np.uint8)
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description="LGE stage-2 scar cascade.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the ROI crop dataset")
    b.add_argument("--limit", type=int, default=None)
    p = sub.add_parser("predict", help="cascade inference on one case")
    p.add_argument("--image", required=True)
    p.add_argument("--stage1", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--trainer", default=None)
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--device", default="cuda")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.cmd == "build":
        build_roi_dataset(cfg, limit=args.limit)
    else:
        predict_cascade(cfg, Path(args.image), Path(args.stage1), Path(args.out),
                        trainer=args.trainer, folds=tuple(args.folds), tta=not args.no_tta,
                        device=args.device)


if __name__ == "__main__":
    main()
