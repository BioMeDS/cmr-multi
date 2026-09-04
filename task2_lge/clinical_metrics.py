#!/usr/bin/env python3
# ============================================================================
# task2_lge/clinical_metrics.py
#
# Purpose:
#   Task-2 clinical quantification from LGE SAX segmentations:
#     * myocardial mass (g) = MYO volume (mL) × 1.05 g/mL,
#     * scar volume (mL) and scar MASS (g) = scar volume × 1.05,
#     * scar burden (%) = scar volume / MYO volume × 100.
#   Ground-truth scar mass is the xlsx `Scar_Quality` column (verified milestone 1
#   to equal scar_volume×1.05 exactly). Scoring: vPCC + RAE (zero-GT excluded).
#
# Inputs:   predicted LGE SAX label volumes (network indices) + their affines,
#           and LGE dataset_lge.xlsx (SAX sheet) for GT scar mass.
# Outputs:  per-patient scar mass dict + (vPCC, RAE) when GT is available.
# Pipeline: milestone 6; consumed by evaluate.py.
# ============================================================================
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config, Config                  # noqa: E402
from common.io import load_label, spacing_from_affine          # noqa: E402
from common.metrics import volume_ml, pearson_cc, relative_absolute_error  # noqa: E402
from common.postprocess_run import load_structures             # noqa: E402


def _patient_id(stem: str) -> int:
    digits = re.findall(r"\d+", stem.replace(".nii", ""))
    return int(digits[-1]) if digits else -1


def scar_mass_g(label: np.ndarray, scar_idx: int, spacing, density: float = 1.05) -> float:
    return volume_ml(label == scar_idx, spacing) * density


def myo_mass_g(label: np.ndarray, myo_idx: int, spacing, density: float = 1.05) -> float:
    # MYO and SCAR both occupy myocardium; mass should include scarred tissue.
    return volume_ml(label == myo_idx, spacing) * density


def scar_burden_pct(label: np.ndarray, scar_idx: int, myo_idx: int, spacing) -> float:
    myo = volume_ml((label == myo_idx) | (label == scar_idx), spacing)
    scar = volume_ml(label == scar_idx, spacing)
    return float(scar / myo * 100.0) if myo > 0 else float("nan")


def read_gt_scar_mass(cfg: Config) -> Dict[int, float]:
    """patient_id -> GT scar mass (g) from the LGE SAX sheet `Scar_Quality`."""
    path = cfg.xlsx_path("LGE")
    df = pd.read_excel(path, sheet_name="SAX")
    id_col = "patient_id" if "patient_id" in df.columns else df.columns[0]
    return {int(r[id_col]): float(r["Scar_Quality"]) for _, r in df.iterrows()
            if pd.notna(r.get("Scar_Quality"))}


def scar_mass_for_prediction(pred_path: Path, structures: Dict[int, str],
                             density: float = 1.05) -> Tuple[float, float]:
    """Return (scar_mass_g, scar_burden_pct) for one predicted LGE SAX label file."""
    name_to_idx = {v: k for k, v in structures.items()}
    scar_idx = name_to_idx.get("SCAR")
    myo_idx = name_to_idx.get("MYO")
    vol = load_label(pred_path)
    spacing = spacing_from_affine(vol.affine, n_spatial=min(3, vol.data.ndim))
    mass = scar_mass_g(vol.data, scar_idx, spacing, density) if scar_idx else float("nan")
    burden = (scar_burden_pct(vol.data, scar_idx, myo_idx, spacing)
              if scar_idx and myo_idx else float("nan"))
    return mass, burden


def evaluate_scar_mass(cfg: Config, pred_dir: Path, dataset: str = "Dataset021_LGE_SAX"
                       ) -> Dict:
    """
    Compute predicted scar mass per patient from a folder of LGE SAX predictions
    and compare to GT `Scar_Quality`: returns per-patient table + vPCC + RAE.
    """
    structures = load_structures(cfg, dataset)
    density = float(cfg.get("evaluation", "myocardium_density_g_per_ml", default=1.05))
    gt = read_gt_scar_mass(cfg)

    rows = []
    for p in sorted(Path(pred_dir).glob("*.nii.gz")):
        pid = _patient_id(p.stem)
        mass, burden = scar_mass_for_prediction(p, structures, density)
        rows.append({"patient_id": pid, "pred_scar_mass_g": mass,
                     "pred_scar_burden_pct": burden,
                     "gt_scar_mass_g": gt.get(pid, float("nan"))})
    df = pd.DataFrame(rows).sort_values("patient_id")
    vpcc = pearson_cc(df["pred_scar_mass_g"], df["gt_scar_mass_g"])
    rae = relative_absolute_error(df["pred_scar_mass_g"], df["gt_scar_mass_g"])
    return {"per_patient": df, "vPCC": vpcc, "RAE": rae}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="LGE scar-mass clinical metrics.")
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--dataset", default="Dataset021_LGE_SAX")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = evaluate_scar_mass(cfg, Path(args.pred_dir), args.dataset)
    print(res["per_patient"].to_string(index=False))
    print(f"\nvPCC = {res['vPCC']:.4f}   RAE = {res['RAE']:.4f}")
