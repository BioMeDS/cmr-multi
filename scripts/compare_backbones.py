"""Score backbone arms against each other on the validation set.

Each arm's predictions are scored per structure with the same Dice convention as
the challenge (a structure absent from both prediction and ground truth counts
as 1.0), so arms can be compared directly.

Label maps and validation paths come from :mod:`src.data.registry`; filesystem
roots come from the config. Nothing is duplicated here.

A backbone comparison is only meaningful if the arms differ in architecture
alone. ``scripts/audit_controlled.py`` verifies that; note that the ``mednext``
arm also changes the optimiser (AdamW 1e-3 vs SGD 1e-2), which is why the
``adamw`` control arm exists.

Examples::

    # Every arm that has predictions, all sub-problems
    python scripts/compare_backbones.py --arms mednext nnunet adamw

    # Long-axis views only, against a specific predictions root
    python scripts/compare_backbones.py --arms mednext nnunet \
        --subproblems cine_2ch cine_4ch lge_2ch lge_4ch lge_ras
"""
from __future__ import annotations

import argparse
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

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def score_subproblem(
    subproblem: SubProblem, predictions_dir: Path, ground_truth_dir: Path
) -> dict[str, list[float]] | None:
    """Per-structure Dice for one sub-problem, or ``None`` if no predictions.

    Cases present in the ground truth but missing from the predictions are
    skipped with a warning rather than scored as zero, so a partially finished
    inference run does not silently look like a bad model.
    """
    if not predictions_dir.is_dir():
        return None
    per_structure: dict[str, list[float]] = {
        name: [] for name in subproblem.foreground_labels.values()
    }
    scored = 0
    for gt_path in sorted(ground_truth_dir.glob("*.nii.gz")):
        pred_path = predictions_dir / gt_path.name
        if not pred_path.exists():
            continue
        gt = np.asanyarray(nib.load(str(gt_path)).dataobj)
        pred = np.asanyarray(nib.load(str(pred_path)).dataobj)
        if pred.shape != gt.shape:
            logging.warning(
                "%s: shape mismatch %s vs %s, skipping",
                gt_path.name, pred.shape, gt.shape,
            )
            continue
        for index, name in subproblem.foreground_labels.items():
            per_structure[name].append(dice_score(pred, gt, index))
        scored += 1
    return per_structure if scored else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--arms", nargs="+", required=True, metavar="ARM",
                        help="arm names; predictions are read from "
                             "<output_dir>/predictions/<arm>/<subproblem>/")
    parser.add_argument("--subproblems", nargs="+", choices=ALL_NAMES,
                        default=list(ALL_NAMES), metavar="NAME")
    parser.add_argument("--predictions-root", type=Path, default=None,
                        help="override <output_dir>/predictions")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    try:
        config = Config.from_yaml(args.config)
    except (ConfigError, FileNotFoundError) as exc:
        logging.error("%s", exc)
        return 2

    if config.paths.validation_root is None:
        logging.error("paths.validation_root is not set in %s", args.config)
        return 2
    predictions_root = args.predictions_root or (config.paths.output_dir / "predictions")

    # task -> arm -> pooled per-structure Dice values
    pooled: dict[int, dict[str, list[float]]] = {1: {}, 2: {}}
    width = max(len(a) for a in args.arms) + 2

    for name in args.subproblems:
        subproblem = get_subproblem(name)
        gt_dir = config.paths.validation_root / subproblem.validation_relative_path / "anno"
        if not gt_dir.is_dir():
            logging.warning("%s: no ground truth at %s", name, gt_dir)
            continue

        scores = {
            arm: score_subproblem(subproblem, predictions_root / arm / name, gt_dir)
            for arm in args.arms
        }
        available = {arm: s for arm, s in scores.items() if s is not None}
        if not available:
            continue

        n_cases = len(next(iter(available.values()))[
            next(iter(subproblem.foreground_labels.values()))
        ])
        print(f"\n--- {name}  ({subproblem.configuration}, n={n_cases})")
        print("    " + "structure".ljust(14)
              + "".join(arm.rjust(width) for arm in args.arms))
        for structure in subproblem.foreground_labels.values():
            cells = "".join(
                (f"{mean(scores[arm][structure]):.3f}" if scores[arm] else "-").rjust(width)
                for arm in args.arms
            )
            print("    " + structure.ljust(14) + cells)
        means = {}
        for arm, per_structure in available.items():
            values = [v for vals in per_structure.values() for v in vals]
            means[arm] = mean(values)
            pooled[subproblem.task].setdefault(arm, []).extend(values)
        print("    " + "MEAN".ljust(14)
              + "".join((f"{means[arm]:.3f}" if arm in means else "-").rjust(width)
                        for arm in args.arms))

    print("\n" + "=" * (18 + width * len(args.arms)))
    print("Pooled Dice by task")
    print("=" * (18 + width * len(args.arms)))
    print("    " + "task".ljust(14) + "".join(a.rjust(width) for a in args.arms))
    for task, label in ((1, "Task 1 (Cine)"), (2, "Task 2 (LGE)")):
        if not pooled[task]:
            continue
        print("    " + label.ljust(14) + "".join(
            (f"{mean(pooled[task][a]):.4f}" if a in pooled[task] else "-").rjust(width)
            for a in args.arms))
    print("\nNote: challenge task scores also weight EF and scar mass, which come "
          "from the\nshort-axis specialists and are unaffected by the long-axis "
          "backbone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
