"""Assemble the CMR-MULTI validation submission.zip from predicted masks.

Takes the per-sub-problem predicted masks in ~/cmr_val_preds/<key>/, and:
  1. routes each into the challenge tree (task1_cine/<VIEW>/, task2_lge/<VIEW>/);
  2. RENUMBERS released IDs -> sequential 001..N per view (files AND JSON keys),
     because the released val IDs (106-120, 041-047, 081-094) are offset from the
     scorer's ground-truth IDs -- keying by released IDs yields all-zero scores;
  3. computes ef_predictions.json (LVEF %, CINE SAX) and mass_predictions.json
     (scar mass grams, LGE SAX);
  4. zips task1_cine/ + task2_lge/ at the archive root.

Label integers already follow the challenge order (registry == spec), so no
relabelling. EF uses cavity voxel-count ratios per cardiac phase (absolute voxel
volume cancels), with the packing axis order auto-selected per case by picking
the reshape that yields the smoothest phase-volume curve.
"""
from __future__ import annotations
import json, os, shutil, glob, zipfile
from pathlib import Path
import numpy as np
import nibabel as nib

# Paths are environment-driven so nothing is tied to a particular account.
#   CMR_VAL_PREDS      per-view prediction tree (output of predict_specialists.py)
#   CMR_VAL_ROOT       released validation data (holds CINE_MULTI/id_slice_info_valid.json)
#   CMR_VAL_SUBMISSION directory to assemble the submission in
_ROOT = Path(os.environ.get("CMR_ROOT", Path.home() / "cmr"))
PREDS = Path(os.environ.get("CMR_VAL_PREDS", _ROOT / "val_preds"))
VAL_ROOT = Path(os.environ.get("CMR_VAL_ROOT", _ROOT / "val"))
OUT = Path(os.environ.get("CMR_VAL_SUBMISSION", _ROOT / "val_submission"))
SLICE_INFO_PATH = VAL_ROOT / "CINE_MULTI" / "id_slice_info_valid.json"


def _load_slice_info() -> dict:
    """Phase counts per case; read lazily so importing this module needs no data."""
    if not SLICE_INFO_PATH.is_file():
        raise SystemExit(
            f"slice-info file not found: {SLICE_INFO_PATH}\n"
            "Set CMR_VAL_ROOT to the released validation data directory."
        )
    return json.loads(SLICE_INFO_PATH.read_text())
MYO_DENSITY = 1.05  # g/mL

# key -> (task_dir, VIEW, PREFIX)
VIEWS = {
    "cine_sax": ("task1_cine", "SAX", "CINE_SAX"),
    "cine_2ch": ("task1_cine", "2CH", "CINE_2CH"),
    "cine_4ch": ("task1_cine", "4CH", "CINE_4CH"),
    "lge_sax":  ("task2_lge",  "SAX", "LGE_SAX"),
    "lge_2ch":  ("task2_lge",  "2CH", "LGE_2CH"),
    "lge_4ch":  ("task2_lge",  "4CH", "LGE_4CH"),
    "lge_ras":  ("task2_lge",  "RAS", "LGE_RAS"),
}
CINE_LV_CAVITY = 2   # cine_sax label map: 1 myo, 2 cavity, 3 rv
LGE_SCAR = 3         # lge_sax label map: 1 cavity, 2 myo, 3 scar, 4 rv


def orig_id(name: str) -> str:
    return name.split("_")[-1].replace(".nii.gz", "")


def compute_ef_percent(mask_path: str, n_tp: int) -> float | None:
    """LVEF %% from a packed (X,Y,slices*timepoints) cavity mask.
    Auto-selects time_major vs slice_major by smoothest phase-volume curve."""
    if not n_tp:
        return None
    seg = np.asanyarray(nib.load(mask_path).dataobj)
    x, y, z = seg.shape
    n_sl = z // n_tp
    if n_sl == 0:
        return None
    # A few cases have an irregular z (e.g. 305 = 25*12 + 5); drop the trailing
    # leftover frames so the stack reshapes cleanly into (phases x slices).
    z_use = n_sl * n_tp
    if z_use != z:
        seg = seg[:, :, :z_use]
        z = z_use
    best = None
    for order in ("time_major", "slice_major"):
        if order == "time_major":
            r = seg.reshape(x, y, n_tp, n_sl); tp_axis = 2
        else:
            r = seg.reshape(x, y, n_sl, n_tp); tp_axis = 3
        counts = np.array([(np.take(r, t, axis=tp_axis) == CINE_LV_CAVITY).sum()
                           for t in range(n_tp)], dtype=float)
        rng = counts.max() - counts.min()
        smooth = (np.abs(np.diff(counts)).sum() / rng) if rng > 0 else 1e9
        if best is None or smooth < best[0]:
            best = (smooth, counts)
    counts = best[1]
    edv, esv = counts.max(), counts.min()
    return round(float((edv - esv) / edv * 100.0), 2) if edv > 0 else 0.0


def compute_scar_mass_g(mask_path: str) -> float:
    img = nib.load(mask_path)
    seg = np.asanyarray(img.dataobj)
    vox_ml = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
    return round(float((seg == LGE_SCAR).sum()) * vox_ml * MYO_DENSITY, 4)


def main() -> None:
    slice_info = _load_slice_info()
    if OUT.exists():
        shutil.rmtree(OUT)
    ef_pred: dict[str, float | None] = {}
    mass_pred: dict[str, float] = {}
    summary = []

    for key, (tdir, view, prefix) in VIEWS.items():
        masks = sorted(glob.glob(str(PREDS / key / "*.nii.gz")),
                       key=lambda p: int(orig_id(Path(p).name)))
        vdir = OUT / tdir / view
        vdir.mkdir(parents=True, exist_ok=True)
        for rank, m in enumerate(masks, start=1):
            new = f"{prefix}_{rank:03d}"
            shutil.copy2(m, vdir / f"{new}.nii.gz")
            oid = orig_id(Path(m).name)
            if key == "cine_sax":
                ef_pred[new] = compute_ef_percent(m, slice_info.get(oid))
            elif key == "lge_sax":
                mass_pred[new] = compute_scar_mass_g(m)
        summary.append(f"  {key}: {len(masks)} -> {view}/ ({prefix}_001..{prefix}_{len(masks):03d})")

    (OUT / "task1_cine").mkdir(parents=True, exist_ok=True)
    (OUT / "task2_lge").mkdir(parents=True, exist_ok=True)
    json.dump(ef_pred, open(OUT / "task1_cine" / "ef_predictions.json", "w"), indent=2)
    json.dump(mass_pred, open(OUT / "task2_lge" / "mass_predictions.json", "w"), indent=2)

    zip_path = OUT / "submission.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for tdir in ("task1_cine", "task2_lge"):
            for f in sorted((OUT / tdir).rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(OUT))

    print("Submission assembled:")
    print("\n".join(summary))
    print(f"\n  ef_predictions.json  : {len(ef_pred)} patients, "
          f"{sum(v is None for v in ef_pred.values())} null")
    print(f"  mass_predictions.json: {len(mass_pred)} patients")
    print(f"  EF values: {ef_pred}")
    print(f"  scar mass (g): {mass_pred}")
    print(f"\n  -> {zip_path}")


if __name__ == "__main__":
    main()
