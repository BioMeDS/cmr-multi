#!/usr/bin/env python3
# ============================================================================
# task1_cine/clinical_metrics.py
#
# Purpose:
#   Task-1 functional quantification (LVEF). Provides physical LV-cavity volume
#   helpers and the LVEF formula, plus parsing of the messy xlsx LVEF column.
#
#   ⚠️ STATUS — EF METRIC DEFERRED. Milestone 1 showed predicted EF from the
#   provided segmentations does NOT correlate with the xlsx LVEF (Pearson 0.14
#   across all volumetric/area methods; see reports/01_findings.md). These helpers
#   are correct and unit-tested for VOLUMES, but the end-to-end EF prediction is
#   intentionally NOT wired into evaluate.py until the intended computation /
#   temporal layout is clarified. Use `lvef_from_volumes` only for experiments.
#
# Inputs:   LV-cavity volumes (mL) or a CINE SAX label volume + affine.
# Outputs:  EDV/ESV/LVEF (experimental); parsed GT LVEF.
# Pipeline: milestone 6 (deferred portion); GT parsing reused if EF is revived.
# ============================================================================
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config, Config              # noqa: E402
from common.metrics import volume_ml, pearson_cc           # noqa: E402
from common.cine_temporal import parse_lvef                # noqa: E402


def lv_cavity_volume_ml(label: np.ndarray, lv_idx: int, spacing: Sequence[float]) -> float:
    """Physical LV blood-pool volume (mL) from the affine spacing."""
    return volume_ml(label == lv_idx, spacing)


def lvef_from_volumes(edv_ml: float, esv_ml: float) -> float:
    """LVEF (%) = (EDV - ESV) / EDV * 100."""
    return float((edv_ml - esv_ml) / edv_ml * 100.0) if edv_ml > 0 else float("nan")


def read_gt_lvef(cfg: Config) -> Dict[int, float]:
    """patient_id -> GT LVEF (%) from the CINE SAX sheet (parses '53.27%' etc.)."""
    df = pd.read_excel(cfg.xlsx_path("CINE"), sheet_name="SAX")
    id_col = "patient_id" if "patient_id" in df.columns else df.columns[0]
    out: Dict[int, float] = {}
    for _, r in df.iterrows():
        ef = parse_lvef(r.get("LVEF"))
        if ef is not None:
            out[int(r[id_col])] = ef
    return out


# Deliberately NO evaluate_lvef(...) entry point wired into evaluate.py — the EF
# metric is deferred (see module header). Revisit once the layout is confirmed.

if __name__ == "__main__":
    cfg = load_config()
    gt = read_gt_lvef(cfg)
    print(f"Parsed {len(gt)} GT LVEF values; range "
          f"{min(gt.values()):.1f}–{max(gt.values()):.1f}%  (EF metric is DEFERRED)")
