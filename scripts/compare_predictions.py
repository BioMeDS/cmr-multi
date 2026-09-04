"""Compare two prediction sets on segmentation and clinical metrics.

Scores each arm against the validation annotations and reports the difference,
so the effect of a change -- more folds in the ensemble, a different backbone,
a post-processing step -- can be read directly.

Metrics follow the challenge definitions:

* Dice per structure, pooled per task. A structure absent from both prediction
  and ground truth counts as 1.0.
* Ejection fraction from the Cine SAX cavity mask, Pearson-correlated against the
  same quantity derived from the annotations. The packed ``(X, Y, slices x
  phases)`` axis is unpacked with the challenge slice-information file.
* Scar mass from the LGE SAX scar label, reported as volumetric Pearson
  correlation and relative absolute error.

Hausdorff and ASD are deliberately omitted: the local implementation uses the
95th percentile where the official scorer uses the maximum, so those two are not
comparable to leaderboard numbers.

Example::

    python scripts/compare_predictions.py --arms submitted_3fold submitted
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
from src.data.registry import ALL_NAMES, SubProblem, get_subproblem  # noqa: E402
from src.evaluation.metrics import dice_score  # noqa: E402
from src.evaluation.scoring import pearson, relative_absolute_error  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
MYOCARDIUM_DENSITY_G_PER_ML = 1.05


def _label(subproblem: SubProblem, structure: str) -> int | None:
    for index, name in subproblem.labels.items():
        if name == structure:
            return index
    return None


def ejection_fraction(mask_path: Path, n_phases: int, cavity_label: int) -> float | None:
    """LVEF (%) from a packed ``(X, Y, slices x phases)`` cavity mask.

    The packing order is not recorded per case, so both interpretations are
    tried and the one giving the smoother phase-volume curve is kept -- a real
    cardiac cycle varies gradually, a mis-ordered one jumps.
    """
    if not n_phases:
        return None
    seg = np.asanyarray(nib.load(str(mask_path)).dataobj)
    x, y, z = seg.shape
    n_slices = z // n_phases
    if n_slices == 0:
        return None
    seg = seg[:, :, : n_slices * n_phases]

    best: tuple[float, np.ndarray] | None = None
    for order in ("time_major", "slice_major"):
        if order == "time_major":
            reshaped, axis = seg.reshape(x, y, n_phases, n_slices), 2
        else:
            reshaped, axis = seg.reshape(x, y, n_slices, n_phases), 3
        counts = np.array(
            [(np.take(reshaped, t, axis=axis) == cavity_label).sum() for t in range(n_phases)],
            dtype=float,
        )
        spread = counts.max() - counts.min()
        roughness = float(np.abs(np.diff(counts)).sum() / spread) if spread > 0 else np.inf
        if best is None or roughness < best[0]:
            best = (roughness, counts)

    assert best is not None
    counts = best[1]
    edv, esv = counts.max(), counts.min()
    return float((edv - esv) / edv * 100.0) if edv > 0 else 0.0


def scar_mass_g(mask_path: Path, scar_label: int) -> float:
    """Scar mass in grams from a segmentation, using its own voxel spacing."""
    image = nib.load(str(mask_path))
    seg = np.asanyarray(image.dataobj)
    voxel_ml = float(np.prod(image.header.get_zooms()[:3])) / 1000.0
    return float((seg == scar_label).sum()) * voxel_ml * MYOCARDIUM_DENSITY_G_PER_ML


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--arms", nargs="+", required=True, metavar="ARM")
    parser.add_argument("--predictions-root", type=Path, default=None)
    parser.add_argument("--slice-info", type=Path, default=None,
                        help="challenge slice-information JSON (default: "
                             "<validation_root>/CINE_MULTI/id_slice_info_valid.json)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    try:
        config = Config.from_yaml(args.config)
    except (ConfigError, FileNotFoundError) as exc:
        logging.error("%s", exc)
        return 2
    if config.paths.validation_root is None:
        logging.error("paths.validation_root is not set")
        return 2

    root = args.predictions_root or (config.paths.output_dir / "predictions")
    slice_info_path = args.slice_info or (
        config.paths.validation_root / "CINE_MULTI" / "id_slice_info_valid.json"
    )
    slice_info = json.loads(slice_info_path.read_text()) if slice_info_path.is_file() else {}
    if not slice_info:
        logging.warning("no slice-information file at %s; EF will be skipped", slice_info_path)

    width = max(max(len(a) for a in args.arms), 12) + 2
    pooled: dict[int, dict[str, list[float]]] = {1: {a: [] for a in args.arms},
                                                 2: {a: [] for a in args.arms}}

    print("Per-structure Dice")
    print("=" * (20 + width * len(args.arms)))
    for name in ALL_NAMES:
        subproblem = get_subproblem(name)
        gt_dir = config.paths.validation_root / subproblem.validation_relative_path / "anno"
        if not gt_dir.is_dir():
            continue
        scores: dict[str, dict[str, list[float]]] = {}
        for arm in args.arms:
            pred_dir = root / arm / name
            if not pred_dir.is_dir():
                continue
            per_structure: dict[str, list[float]] = {
                s: [] for s in subproblem.foreground_labels.values()
            }
            for gt_path in sorted(gt_dir.glob("*.nii.gz")):
                pred_path = pred_dir / gt_path.name
                if not pred_path.exists():
                    continue
                gt = np.asanyarray(nib.load(str(gt_path)).dataobj)
                pred = np.asanyarray(nib.load(str(pred_path)).dataobj)
                if pred.shape != gt.shape:
                    continue
                for index, structure in subproblem.foreground_labels.items():
                    per_structure[structure].append(dice_score(pred, gt, index))
            if any(per_structure.values()):
                scores[arm] = per_structure
                pooled[subproblem.task][arm].extend(
                    v for values in per_structure.values() for v in values
                )
        if len(scores) < 1:
            continue
        print(f"\n--- {name}")
        print("    " + "structure".ljust(16) + "".join(a.rjust(width) for a in args.arms))
        for structure in subproblem.foreground_labels.values():
            row = "".join(
                (f"{mean(scores[a][structure]):.4f}" if a in scores else "-").rjust(width)
                for a in args.arms
            )
            print("    " + structure.ljust(16) + row)

    print("\n" + "=" * (20 + width * len(args.arms)))
    print("Pooled Dice")
    print("=" * (20 + width * len(args.arms)))
    print("    " + "task".ljust(16) + "".join(a.rjust(width) for a in args.arms))
    for task, label in ((1, "Task 1 (Cine)"), (2, "Task 2 (LGE)")):
        if not any(pooled[task].values()):
            continue
        print("    " + label.ljust(16) + "".join(
            (f"{mean(pooled[task][a]):.4f}" if pooled[task][a] else "-").rjust(width)
            for a in args.arms))

    # --- clinical metrics -------------------------------------------------
    cine_sax = get_subproblem("cine_sax")
    lge_sax = get_subproblem("lge_sax")
    cavity = _label(cine_sax, "lv_cavity")
    scar = _label(lge_sax, "scar")

    print("\n" + "=" * (20 + width * len(args.arms)))
    print("Clinical metrics")
    print("=" * (20 + width * len(args.arms)))

    if slice_info and cavity is not None:
        gt_dir = config.paths.validation_root / cine_sax.validation_relative_path / "anno"
        rows: dict[str, list[float]] = {a: [] for a in args.arms}
        reference: list[float] = []
        for gt_path in sorted(gt_dir.glob("*.nii.gz")):
            case = gt_path.name.split("_")[-1].removesuffix(".nii.gz")
            phases = slice_info.get(case)
            ref = ejection_fraction(gt_path, phases, cavity)
            if ref is None:
                continue
            values = {}
            for arm in args.arms:
                p = root / arm / "cine_sax" / gt_path.name
                values[arm] = ejection_fraction(p, phases, cavity) if p.exists() else None
            if any(v is None for v in values.values()):
                continue
            reference.append(ref)
            for arm in args.arms:
                rows[arm].append(values[arm])
        if reference:
            print("    " + "EF PCC".ljust(16) + "".join(
                f"{pearson(rows[a], reference):.4f}".rjust(width) for a in args.arms))
            print("    " + "EF mean abs err".ljust(16) + "".join(
                f"{mean(abs(p - g) for p, g in zip(rows[a], reference)):.2f}".rjust(width)
                for a in args.arms) + "   (percentage points)")

    if scar is not None:
        gt_dir = config.paths.validation_root / lge_sax.validation_relative_path / "anno"
        rows = {a: [] for a in args.arms}
        reference = []
        for gt_path in sorted(gt_dir.glob("*.nii.gz")):
            preds = {a: root / a / "lge_sax" / gt_path.name for a in args.arms}
            if not all(p.exists() for p in preds.values()):
                continue
            reference.append(scar_mass_g(gt_path, scar))
            for arm in args.arms:
                rows[arm].append(scar_mass_g(preds[arm], scar))
        if reference:
            print("    " + "Scar mass vPCC".ljust(16) + "".join(
                f"{pearson(rows[a], reference):.4f}".rjust(width) for a in args.arms))
            print("    " + "Scar mass RAE".ljust(16) + "".join(
                f"{relative_absolute_error(rows[a], reference):.4f}".rjust(width)
                for a in args.arms))

    print("\nHausdorff and ASD omitted: the local implementation uses the 95th "
          "percentile\nwhere the official scorer uses the maximum, so they are "
          "not comparable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
