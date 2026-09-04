# ============================================================================
# common/splits.py
#
# Purpose:
#   Deterministic 5-fold cross-validation splits that nnU-Net AND our own
#   evaluation share verbatim. Splits are made at the PATIENT level so that
#   multiple nnU-Net cases derived from one patient (e.g. several CINE phases,
#   or 2D frames) never straddle the train/val boundary (no leakage).
#
#   The dataset.xlsx sheets expose no vendor/center column (verified milestone 1),
#   so we fall back to a seeded random patient k-fold. If a stratification key is
#   provided later, `patient_kfold` accepts one.
#
# Inputs:   a list of patient ids (+ optional stratify keys), or a
#           case_id -> patient_id map produced by the converters.
# Outputs:  fold assignments; nnU-Net `splits_final.json`.
# Pipeline: run after conversion, before planning/training.
# ============================================================================
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


def patient_kfold(
    patient_ids: Sequence,
    n_folds: int = 5,
    seed: int = 42,
    stratify: Optional[Sequence] = None,
) -> List[Dict[str, List]]:
    """
    Deterministic k-fold over unique patient ids.

    Args:
        patient_ids: iterable of patient identifiers (duplicates are de-duped).
        n_folds:     number of folds.
        seed:        RNG seed (fixed for reproducibility).
        stratify:    optional per-patient key (e.g. vendor); if given, folds are
                     balanced within each stratum.
    Returns:
        list of {"val_patients": [...], "train_patients": [...]} dicts.
    """
    uniq = sorted(set(patient_ids), key=lambda x: (str(type(x)), x))
    rng = np.random.RandomState(seed)

    # Build per-stratum patient lists.
    if stratify is not None:
        p2s = {}
        for pid, s in zip(patient_ids, stratify):
            p2s[pid] = s
        strata = defaultdict(list)
        for pid in uniq:
            strata[p2s.get(pid)].append(pid)
    else:
        strata = {None: list(uniq)}

    # Assign each patient a fold index, round-robin within shuffled strata.
    fold_of: Dict = {}
    for _, members in sorted(strata.items(), key=lambda kv: str(kv[0])):
        members = list(members)
        rng.shuffle(members)
        for i, pid in enumerate(members):
            fold_of[pid] = i % n_folds

    folds = []
    for k in range(n_folds):
        val = [pid for pid in uniq if fold_of[pid] == k]
        train = [pid for pid in uniq if fold_of[pid] != k]
        folds.append({"val_patients": val, "train_patients": train})
    return folds


def make_nnunet_splits(
    case_to_patient: Dict[str, object],
    n_folds: int = 5,
    seed: int = 42,
    stratify_by_patient: Optional[Dict[object, object]] = None,
) -> List[Dict[str, List[str]]]:
    """
    Expand patient-level folds to nnU-Net `splits_final.json` format: a list of
    `{"train": [case_id, ...], "val": [case_id, ...]}` grouped by patient.
    """
    patients = list(case_to_patient.values())
    strat = ([stratify_by_patient[p] for p in patients]
             if stratify_by_patient else None)
    pfolds = patient_kfold(patients, n_folds=n_folds, seed=seed, stratify=strat)

    by_patient: Dict[object, List[str]] = defaultdict(list)
    for case, pid in case_to_patient.items():
        by_patient[pid].append(case)

    splits = []
    for f in pfolds:
        train = sorted(c for pid in f["train_patients"] for c in by_patient[pid])
        val = sorted(c for pid in f["val_patients"] for c in by_patient[pid])
        splits.append({"train": train, "val": val})
    return splits


def write_splits(splits: List[Dict[str, List[str]]], out_path: Path) -> None:
    """Write nnU-Net splits_final.json (preprocessed/<Dataset>/splits_final.json)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(splits, indent=2))


if __name__ == "__main__":
    # Self-test: 105 patients, 3 phases each -> patient-grouped 5-fold, no leakage.
    c2p = {f"CINE_SAX_{p:03d}_ph{ph}": p for p in range(1, 106) for ph in range(3)}
    splits = make_nnunet_splits(c2p, n_folds=5, seed=42)
    for k, s in enumerate(splits):
        tr_pat = {c.rsplit("_ph", 1)[0] for c in s["train"]}
        va_pat = {c.rsplit("_ph", 1)[0] for c in s["val"]}
        assert not (tr_pat & va_pat), "patient leakage!"
        print(f"fold {k}: train={len(s['train'])} val={len(s['val'])} "
              f"(val patients={len(va_pat)})  no-leak OK")
