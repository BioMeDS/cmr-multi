"""Create reproducible cross-validation splits for nnU-Net v1.

nnU-Net v1 reads ``splits_final.pkl`` from the preprocessed task folder: a
pickled list with one entry per fold, each a dict ``{"train": ndarray,
"val": ndarray}`` of case identifiers. Writing this file ourselves gives
deterministic, optionally stratified folds (e.g. by LVEF / scar-quality bins).

Case identifiers must match the nnU-Net case names (the label filename stem,
without ``.nii.gz``).
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np

from src.config import Config
from src.data.registry import SubProblem

logger = logging.getLogger(__name__)


def _case_ids_from_labels(task_dir: Path) -> list[str]:
    """Collect nnU-Net case identifiers from ``labelsTr``."""
    labels_dir = task_dir / "labelsTr"
    return sorted(p.name[: -len(".nii.gz")] for p in labels_dir.glob("*.nii.gz"))


def make_kfold_splits(
    case_ids: list[str],
    n_folds: int,
    seed: int,
    strata: list[int] | None = None,
) -> list[dict[str, np.ndarray]]:
    """Build ``n_folds`` train/val splits, optionally stratified.

    Args:
        case_ids: Ordered list of nnU-Net case identifiers.
        n_folds: Number of folds.
        seed: RNG seed for reproducibility.
        strata: Optional per-case integer stratum labels (same length/order).

    Returns:
        List of ``{"train": ndarray, "val": ndarray}`` dicts, one per fold.
    """
    ids = np.array(case_ids)
    rng = np.random.default_rng(seed)
    n = len(ids)
    fold_assignment = np.empty(n, dtype=int)

    if strata is not None and len(strata) == n:
        strata_arr = np.array(strata)
        for value in np.unique(strata_arr):
            idx = np.where(strata_arr == value)[0]
            rng.shuffle(idx)
            fold_assignment[idx] = np.arange(len(idx)) % n_folds
    else:
        perm = rng.permutation(n)
        fold_assignment[perm] = np.arange(n) % n_folds

    splits: list[dict[str, np.ndarray]] = []
    for fold in range(n_folds):
        val_mask = fold_assignment == fold
        splits.append({"train": ids[~val_mask], "val": ids[val_mask]})
    return splits


def write_splits(cfg: Config, sp: SubProblem, strata: list[int] | None = None) -> Path:
    """Generate and write ``splits_final.pkl`` for a sub-problem.

    Returns:
        Path to the written splits file.
    """
    task_dir = cfg.paths.nnunet_raw_data / sp.task_name
    case_ids = _case_ids_from_labels(task_dir)
    if not case_ids:
        raise FileNotFoundError(f"No labels found for {sp.task_name}; convert first.")

    splits = make_kfold_splits(case_ids, cfg.n_folds, cfg.random_seed, strata)

    out_dir = cfg.paths.nnunet_preprocessed / sp.task_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "splits_final.pkl"
    with out_path.open("wb") as fh:
        pickle.dump(splits, fh)
    logger.info(
        "[%s] wrote %d-fold splits for %d cases -> %s",
        sp.name, cfg.n_folds, len(case_ids), out_path,
    )
    return out_path
