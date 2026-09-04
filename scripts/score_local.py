"""Reproduce the CMR-MULTI challenge score locally from a per-view prediction tree.

The leaderboard is the authority, but it only accepts a submission and returns one
number. This computes every term of the challenge formula from predictions on disk,
so that experiments which were never submitted can be placed on the same scale.

Two conventions matter and are easy to get wrong:

* **Hausdorff.** The official scorer uses the maximum, not the 95th percentile. On
  this data they differ by several millimetres, so a local score computed with
  ``hd_percentile=95`` is not comparable to the leaderboard.
* **Relative absolute error.** Several definitions are in circulation. Pass
  ``--rae-mode`` to select one; ``--calibrate`` reports all of them against a known
  leaderboard value so the matching convention can be identified.

The scoring formula::

    Task1 = 0.7 (0.4 DSC + 0.3/(1+HD) + 0.3/(1+ASD)) + 0.3 max(0, EF_PCC)
    Task2 = 0.7 DSC + 0.3 (0.5 max(0, mass_vPCC) + 0.5/(1+mass_RAE))
    Overall = (Task1 + Task2) / 2

Example::

    python scripts/score_local.py --arm submitted_3fold --calibrate
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from statistics import mean

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config, ConfigError  # noqa: E402
from src.data.registry import ALL_NAMES, get_subproblem  # noqa: E402
from src.evaluation.metrics import assd, dice_score, hausdorff  # noqa: E402
from src.evaluation.scoring import pearson  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
MYOCARDIUM_DENSITY_G_PER_ML = 1.05


def relative_absolute_error(pred: list[float], gt: list[float], mode: str) -> float:
    """Relative absolute error under one of the conventions in circulation.

    ``per_case`` averages |p-g|/g over cases, which is undefined when a case has no
    scar; ``nonzero`` averages only over cases that do; ``pooled`` divides the total
    absolute error by the total truth, which is defined everywhere and insensitive
    to empty cases.
    """
    p, g = np.asarray(pred, float), np.asarray(gt, float)
    if mode == "pooled":
        return float(np.abs(p - g).sum() / max(g.sum(), 1e-9))
    if mode == "nonzero":
        m = g > 0
        return float(np.mean(np.abs(p[m] - g[m]) / g[m])) if m.any() else float("nan")
    if mode == "per_case":
        return float(np.mean(np.abs(p - g) / np.maximum(g, 1e-9)))
    if mode == "per_case_floor1":
        return float(np.mean(np.abs(p - g) / np.maximum(g, 1.0)))
    raise ValueError(f"unknown rae mode: {mode}")


def collect(config: Config, root: Path, arm: str, hd_percentile: float):
    """Per-task Dice/HD/ASD pools and the two clinical series."""
    pools: dict[int, dict[str, list[float]]] = {
        1: {"dice": [], "hd": [], "asd": []}, 2: {"dice": [], "hd": [], "asd": []}
    }
    ef_pred: list[float] = []
    ef_true: list[float] = []
    mass_pred: list[float] = []
    mass_true: list[float] = []

    slice_info_path = config.paths.validation_root / "CINE_MULTI" / "id_slice_info_valid.json"
    slice_info = json.loads(slice_info_path.read_text()) if slice_info_path.is_file() else {}

    for name in ALL_NAMES:
        sp = get_subproblem(name)
        gt_dir = config.paths.validation_root / sp.validation_relative_path / "anno"
        pred_dir = root / arm / name
        if not (gt_dir.is_dir() and pred_dir.is_dir()):
            continue
        for gt_path in sorted(gt_dir.glob("*.nii.gz")):
            pred_path = pred_dir / gt_path.name
            if not pred_path.exists():
                continue
            gt_img = nib.load(str(gt_path))
            gt = np.asanyarray(gt_img.dataobj)
            pred = np.asanyarray(nib.load(str(pred_path)).dataobj)
            if pred.shape != gt.shape:
                logging.warning("%s: shape mismatch, skipped", gt_path.name)
                continue
            spacing = tuple(float(s) for s in gt_img.header.get_zooms()[:3])
            for index, structure in sp.foreground_labels.items():
                pools[sp.task]["dice"].append(dice_score(pred, gt, index))
                if sp.task == 1:  # HD and ASD are scored for Task 1 only
                    h = hausdorff(pred, gt, index, spacing, percentile=hd_percentile)
                    a = assd(pred, gt, index, spacing)
                    if h == h:
                        pools[1]["hd"].append(h)
                    if a == a:
                        pools[1]["asd"].append(a)
            if name == "cine_sax" and slice_info:
                case = gt_path.name.split("_")[-1].removesuffix(".nii.gz")
                phases = slice_info.get(case)
                cavity = next(i for i, n in sp.labels.items() if n == "lv_cavity")
                a_ef = _ef(gt, phases, cavity)
                b_ef = _ef(pred, phases, cavity)
                if a_ef is not None and b_ef is not None:
                    ef_true.append(a_ef)
                    ef_pred.append(b_ef)
            if name == "lge_sax":
                scar = next(i for i, n in sp.labels.items() if n == "scar")
                voxel_ml = float(np.prod(gt_img.header.get_zooms()[:3])) / 1000.0
                mass_true.append(float((gt == scar).sum()) * voxel_ml * MYOCARDIUM_DENSITY_G_PER_ML)
                mass_pred.append(float((pred == scar).sum()) * voxel_ml * MYOCARDIUM_DENSITY_G_PER_ML)
    return pools, (ef_pred, ef_true), (mass_pred, mass_true)


def _ef(seg: np.ndarray, n_phases: int | None, cavity_label: int) -> float | None:
    """LVEF (%) from a packed cavity mask, picking the smoother packing order."""
    if not n_phases:
        return None
    x, y, z = seg.shape
    n_slices = z // n_phases
    if n_slices == 0:
        return None
    seg = seg[:, :, : n_slices * n_phases]
    best = None
    for order in ("time_major", "slice_major"):
        if order == "time_major":
            r, axis = seg.reshape(x, y, n_phases, n_slices), 2
        else:
            r, axis = seg.reshape(x, y, n_slices, n_phases), 3
        counts = np.array([(np.take(r, t, axis=axis) == cavity_label).sum()
                           for t in range(n_phases)], dtype=float)
        spread = counts.max() - counts.min()
        rough = float(np.abs(np.diff(counts)).sum() / spread) if spread > 0 else np.inf
        if best is None or rough < best[0]:
            best = (rough, counts)
    counts = best[1]
    edv, esv = counts.max(), counts.min()
    return float((edv - esv) / edv * 100.0) if edv > 0 else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--arm", default="submitted_3fold")
    parser.add_argument("--predictions-root", type=Path, default=None)
    parser.add_argument("--hd-percentile", type=float, default=100.0,
                        help="100 matches the leaderboard scorer (default)")
    parser.add_argument("--rae-mode", default="pooled",
                        choices=["pooled", "nonzero", "per_case", "per_case_floor1"])
    parser.add_argument("--calibrate", action="store_true",
                        help="print every RAE convention, to identify the official one")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    try:
        config = Config.from_yaml(args.config)
    except (ConfigError, FileNotFoundError) as exc:
        logging.error("%s", exc)
        return 2
    root = args.predictions_root or (config.paths.output_dir / "predictions")

    pools, (ef_p, ef_g), (mass_p, mass_g) = collect(
        config, root, args.arm, args.hd_percentile)
    if not pools[1]["dice"]:
        logging.error("no measurements; check --arm and predictions root")
        return 1

    dsc1, dsc2 = mean(pools[1]["dice"]), mean(pools[2]["dice"])
    hd, asd_ = mean(pools[1]["hd"]), mean(pools[1]["asd"])
    ef_pcc = pearson(ef_p, ef_g) if ef_p else float("nan")
    vpcc = pearson(mass_p, mass_g) if mass_p else float("nan")

    print(f"\nLocal challenge score, arm '{args.arm}' "
          f"(Hausdorff percentile {args.hd_percentile:g})")
    print("=" * 62)
    print(f"  Cine DSC {dsc1:.4f}   HD {hd:.2f} mm   ASD {asd_:.2f} mm   EF PCC {ef_pcc:.4f}")
    print(f"  LGE  DSC {dsc2:.4f}   mass vPCC {vpcc:.4f}")

    if args.calibrate:
        print("\n  RAE by convention:")
        for mode in ("pooled", "nonzero", "per_case", "per_case_floor1"):
            print(f"    {mode:<18} {relative_absolute_error(mass_p, mass_g, mode):.4f}")

    rae = relative_absolute_error(mass_p, mass_g, args.rae_mode)
    task1 = 0.7 * (0.4 * dsc1 + 0.3 / (1 + hd) + 0.3 / (1 + asd_)) + 0.3 * max(0.0, ef_pcc)
    task2 = 0.7 * dsc2 + 0.3 * (0.5 * max(0.0, vpcc) + 0.5 / (1 + rae))
    print(f"\n  mass RAE ({args.rae_mode}) {rae:.4f}")
    print(f"  Task 1 {task1:.4f}   Task 2 {task2:.4f}   Overall {(task1 + task2) / 2:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
