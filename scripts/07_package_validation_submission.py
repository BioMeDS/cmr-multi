"""Package a Phase-1 Validation *result* submission zip for Codabench.

This is distinct from ``06_package_submission.py`` (which bakes trained models
into a Docker image). Here we take the **predicted masks** produced by
``04_inference.py`` and assemble the exact result-submission tree:

    submission.zip
    ├── task1_cine/
    │   ├── SAX/  CINE_SAX_*.nii.gz
    │   ├── 2CH/  CINE_2CH_*.nii.gz
    │   ├── 4CH/  CINE_4CH_*.nii.gz
    │   └── ef_predictions.json      {"CINE_SAX_001": 61.7, ...}
    └── task2_lge/
        ├── SAX/  LGE_SAX_*.nii.gz
        ├── 2CH/  LGE_2CH_*.nii.gz
        ├── 4CH/  LGE_4CH_*.nii.gz
        ├── RAS/  LGE_RAS_*.nii.gz
        └── mass_predictions.json    {"LGE_SAX_001": 10.6, ...}

Masks are routed by filename (via ``src.data.router``) into the correct
task/view folder, keeping the original filename so it matches the ground truth.
The label integers already follow the challenge order because the registry
label maps are transcribed from the same spec (verified: cine_sax = 1:LV_Myo,
2:LV_Cavity, 3:RV_Cavity; lge_sax = 1:LV_Cavity, 2:LV_Myo, 3:Scar, 4:RV_Cavity;
etc.), so no relabelling is applied.

Clinical JSONs
--------------
* ``mass_predictions.json`` — scar mass (grams) per LGE-SAX patient, computed
  directly from each SAX mask: scar_voxels x voxel_volume_ml x myocardial
  density (default 1.05 g/mL).
* ``ef_predictions.json`` — LVEF (%) per CINE-SAX patient. CINE SAX volumes are
  stored packed as ``(X, Y, slices*timepoints)``; to get per-phase cavity
  volumes we unpack with a slice-info map (``case_id -> n_timepoints``). Supply
  it with ``--sax_slice_info``. If you already have EF values, pass them with
  ``--ef_json`` (or ``--mass_json``) and they are copied through verbatim.

If a clinical value cannot be computed and none is supplied, the patient is
written into the JSON with a null placeholder and a loud warning, so the file is
still structurally valid and you can see exactly which patients need attention.

Usage:
    python scripts/07_package_validation_submission.py \
        --predictions_dir X:/outputs/val_preds \
        --out_dir X:/outputs/submission \
        --sax_slice_info X:/data/cine_sax_slice_info.json
    # -> writes X:/outputs/submission/{task1_cine,task2_lge}/... and submission.zip
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.data.registry import SubProblem  # noqa: E402
from src.data.router import try_route  # noqa: E402
from src.evaluation.clinical import compute_lvef  # noqa: E402
from src.utils.io import load_array, load_nifti, voxel_volume_ml  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402

# Myocardial tissue density (g/mL) — standard CMR value for mass from volume.
DEFAULT_MYO_DENSITY = 1.05


def _stem(path: Path) -> str:
    """Filename without the ``.nii.gz`` extension = the patient/case id."""
    return path.name[: -len(".nii.gz")] if path.name.endswith(".nii.gz") else path.stem


def _label_for(sp: SubProblem, structure: str) -> int | None:
    for idx, name in sp.labels.items():
        if name == structure:
            return idx
    return None


def _unpack_cine_phases(
    seg: np.ndarray, n_tp: int, axis_order: str
) -> np.ndarray | None:
    """Reshape a packed ``(X, Y, slices*timepoints)`` mask to ``(T, X, Y, Z)``.

    Mirrors ``converter._convert_cine_per_timepoint``. Returns None if the third
    axis is not divisible by ``n_tp``.
    """
    x, y, z = seg.shape
    if not n_tp or z % n_tp != 0:
        return None
    n_slices = z // n_tp
    if axis_order == "time_major":
        shape4d = (x, y, n_tp, n_slices)
        tp_axis = 2
    else:  # slice_major
        shape4d = (x, y, n_slices, n_tp)
        tp_axis = 3
    reshaped = seg.reshape(shape4d)
    return np.moveaxis(reshaped, tp_axis, 0)  # -> (T, X, Y, Z)


def _compute_scar_mass_g(path: Path, sp: SubProblem, density: float) -> float | None:
    """Scar mass in grams from one LGE mask, or None if no scar label."""
    scar = _label_for(sp, "scar")
    if scar is None:
        return None
    seg = load_array(path, dtype=np.int16)
    vox_ml = voxel_volume_ml(load_nifti(path))
    scar_ml = float((seg == scar).sum()) * vox_ml
    return scar_ml * density


def _compute_ef_percent(
    path: Path, sp: SubProblem, slice_info: dict[str, int], axis_order: str
) -> float | None:
    """LVEF (%) from one packed CINE-SAX mask, or None if it can't be unpacked."""
    cav = _label_for(sp, "lv_cavity")
    if cav is None:
        return None
    seg = load_array(path, dtype=np.int16)
    n_tp = slice_info.get(_stem(path)) or slice_info.get(_stem(path).split("_")[-1])
    if not n_tp:
        return None
    seg4d = _unpack_cine_phases(seg, int(n_tp), axis_order)
    if seg4d is None:
        return None
    vox_ml = voxel_volume_ml(load_nifti(path))
    return compute_lvef(seg4d, vox_ml, cav).lvef_percent


# Challenge view-folder names per task.
_TASK_DIR = {1: "task1_cine", 2: "task2_lge"}


def main() -> None:
    p = argparse.ArgumentParser(description="Build the Phase-1 validation result zip.")
    p.add_argument("--predictions_dir", required=True, type=Path,
                   help="Folder of predicted .nii.gz masks (GT-matching names).")
    p.add_argument("--out_dir", required=True, type=Path,
                   help="Where the submission tree + submission.zip are written.")
    p.add_argument("--sax_slice_info", type=Path, default=None,
                   help="JSON {case_id: n_timepoints} to unpack CINE SAX for EF.")
    p.add_argument("--cine_axis_order", default="time_major",
                   choices=["time_major", "slice_major"])
    p.add_argument("--myo_density", type=float, default=DEFAULT_MYO_DENSITY,
                   help="Myocardial density g/mL for scar mass (default 1.05).")
    p.add_argument("--ef_json", type=Path, default=None,
                   help="Precomputed EF values to use verbatim instead of computing.")
    p.add_argument("--mass_json", type=Path, default=None,
                   help="Precomputed scar-mass values to use verbatim.")
    p.add_argument("--zip_name", default="submission.zip")
    args = p.parse_args()

    setup_logging()

    preds = sorted(Path(args.predictions_dir).glob("*.nii.gz"))
    if not preds:
        print(f"No .nii.gz predictions found in {args.predictions_dir}")
        sys.exit(1)

    slice_info: dict[str, int] = {}
    if args.sax_slice_info and args.sax_slice_info.exists():
        slice_info = {str(k): int(v) for k, v in
                      json.loads(args.sax_slice_info.read_text()).items()}

    ef_override = json.loads(args.ef_json.read_text()) if args.ef_json else {}
    mass_override = json.loads(args.mass_json.read_text()) if args.mass_json else {}

    out_dir = Path(args.out_dir)
    ef_pred: dict[str, float | None] = {}
    mass_pred: dict[str, float | None] = {}
    counts: dict[str, int] = {}
    n_unrouted = 0

    for pred in preds:
        sp = try_route(pred)
        if sp is None:
            print(f"  skip (unroutable): {pred.name}")
            n_unrouted += 1
            continue
        pid = _stem(pred)

        # 1) place the mask into task{1,2}/<VIEW>/ keeping its filename.
        view_dir = out_dir / _TASK_DIR[sp.task] / sp.view
        view_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pred, view_dir / pred.name)
        counts[f"{_TASK_DIR[sp.task]}/{sp.view}"] = \
            counts.get(f"{_TASK_DIR[sp.task]}/{sp.view}", 0) + 1

        # 2) clinical values from SAX cases (matches the spec's example keys).
        if sp.task == 1 and sp.view == "SAX":
            if pid in ef_override:
                ef_pred[pid] = float(ef_override[pid])
            else:
                val = _compute_ef_percent(pred, sp, slice_info, args.cine_axis_order)
                if val is None:
                    print(f"  WARNING: could not compute EF for {pid} "
                          f"(need --sax_slice_info entry or --ef_json).")
                ef_pred[pid] = round(val, 4) if val is not None else None
        if sp.task == 2 and sp.view == "SAX":
            if pid in mass_override:
                mass_pred[pid] = float(mass_override[pid])
            else:
                val = _compute_scar_mass_g(pred, sp, args.myo_density)
                mass_pred[pid] = round(val, 4) if val is not None else None

    # 3) write the two clinical JSONs.
    (out_dir / _TASK_DIR[1]).mkdir(parents=True, exist_ok=True)
    (out_dir / _TASK_DIR[2]).mkdir(parents=True, exist_ok=True)
    ef_path = out_dir / _TASK_DIR[1] / "ef_predictions.json"
    mass_path = out_dir / _TASK_DIR[2] / "mass_predictions.json"
    ef_path.write_text(json.dumps(ef_pred, indent=2))
    mass_path.write_text(json.dumps(mass_pred, indent=2))

    # 4) zip the two task folders at the archive root.
    zip_path = out_dir / args.zip_name
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for task_dir in (_TASK_DIR[1], _TASK_DIR[2]):
            base = out_dir / task_dir
            for f in sorted(base.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(out_dir))

    # 5) summary.
    print("\nSubmission tree:")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]} mask(s)")
    n_ef_missing = sum(v is None for v in ef_pred.values())
    n_mass_missing = sum(v is None for v in mass_pred.values())
    print(f"\n  ef_predictions.json   : {len(ef_pred)} patient(s), "
          f"{n_ef_missing} with null (need values).")
    print(f"  mass_predictions.json : {len(mass_pred)} patient(s), "
          f"{n_mass_missing} with null.")
    if n_unrouted:
        print(f"  {n_unrouted} file(s) skipped as unroutable.")
    print(f"\nWrote {zip_path}")
    if n_ef_missing or n_mass_missing:
        print("\n  NOTE: null clinical values will score 0 on that term. "
              "Supply --sax_slice_info (EF) and/or --ef_json/--mass_json to fill them.")


if __name__ == "__main__":
    main()
