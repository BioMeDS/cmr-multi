"""Explain the Cine Hausdorff distance and test whether cleanup reduces it.

The challenge scores Task 1 partly on Hausdorff distance, and it uses the
**maximum** rather than the 95th percentile. A maximum is set by the single worst
voxel, so one small false-positive island far from the heart costs as much as a
systematically wrong boundary. This script separates the two.

For every Cine case and structure it reports the maximum Hausdorff, the 95th
percentile, and the gap between them, and splits the maximum into its two
directions. Prediction-to-truth is large when a false positive sits away from the
structure; truth-to-prediction is large when part of the structure is missed. Which
one dominates decides whether cleanup can help at all, since removing components
cannot recover missed anatomy. The script then applies the structural cleanup used
in the submission and recomputes.

Scar is checked separately and is never touched: the cleanup is applied to the
anatomical labels only, and the script verifies that scar voxels are unchanged.

Outputs a summary to stdout, a per-case CSV, and overlay figures of the worst
outliers.

Example::

    python scripts/analyse_hausdorff.py --arm submitted
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config, ConfigError  # noqa: E402
from src.data.registry import SubProblem, get_subproblem  # noqa: E402
from src.postprocessing import pipeline  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
CINE_VIEWS = ("cine_sax", "cine_2ch", "cine_4ch")
logger = logging.getLogger(__name__)


def structural_cleanup(
    seg: np.ndarray, subproblem: SubProblem, min_size: int
) -> np.ndarray:
    """The submitted post-processing chain, via the production implementation.

    Calls :func:`src.postprocessing.pipeline.apply_all` rather than reimplementing
    it, so this measures what the pipeline actually does: fragment removal or
    largest-component per structure, then the anatomical constraints, with the raw
    scar restored afterwards. Passing no image leaves signal-based refinement off,
    matching the submission.
    """
    return pipeline.apply_all(seg, subproblem, image=None, min_component_size=min_size)


def distance_stats(
    pred_mask: np.ndarray, gt_mask: np.ndarray, spacing: tuple[float, ...]
) -> dict[str, float]:
    """All Hausdorff statistics for one structure from a single pair of transforms.

    Returns the symmetric maximum and 95th percentile, plus the two directions.
    Prediction-to-truth is large when a false positive sits away from the
    structure; truth-to-prediction is large when part of the structure is missed.
    Which dominates decides whether cleanup can help, since removing components
    cannot recover anatomy that was never predicted.

    The distance transforms are the expensive step and are computed once here
    rather than per statistic.
    """
    nan = float("nan")
    if not pred_mask.any() or not gt_mask.any():
        return {"max": nan, "p95": nan, "pred_to_gt": nan, "gt_to_pred": nan}
    pred_surface = pred_mask & ~ndimage.binary_erosion(pred_mask)
    gt_surface = gt_mask & ~ndimage.binary_erosion(gt_mask)
    if not pred_surface.any() or not gt_surface.any():
        return {"max": nan, "p95": nan, "pred_to_gt": nan, "gt_to_pred": nan}
    d_pred_to_gt = ndimage.distance_transform_edt(~gt_mask, sampling=spacing)[pred_surface]
    d_gt_to_pred = ndimage.distance_transform_edt(~pred_mask, sampling=spacing)[gt_surface]
    return {
        "max": float(max(d_pred_to_gt.max(), d_gt_to_pred.max())),
        "p95": float(max(np.percentile(d_pred_to_gt, 95), np.percentile(d_gt_to_pred, 95))),
        "pred_to_gt": float(d_pred_to_gt.max()),
        "gt_to_pred": float(d_gt_to_pred.max()),
    }


def island_distance(pred_mask: np.ndarray, gt_mask: np.ndarray,
                    spacing: tuple[float, ...]) -> tuple[float, int]:
    """Distance (mm) from ground truth to the farthest predicted component.

    Returns the distance and the size in voxels of that component, which
    identifies whether a false positive is a small detached island or a large
    over-extension of the structure itself.
    """
    if not pred_mask.any() or not gt_mask.any():
        return float("nan"), 0
    distance_to_gt = ndimage.distance_transform_edt(~gt_mask, sampling=spacing)
    labelled, n = ndimage.label(pred_mask)
    worst_distance, worst_size = 0.0, 0
    for component in range(1, n + 1):
        blob = labelled == component
        d = float(distance_to_gt[blob].max())
        if d > worst_distance:
            worst_distance, worst_size = d, int(blob.sum())
    return worst_distance, worst_size


def save_figure(image: np.ndarray, gt: np.ndarray, pred: np.ndarray,
                cleaned: np.ndarray, title: str, path: Path) -> bool:
    """Overlay ground truth and prediction on the slice holding the worst island."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    stray = pred & ~ndimage.binary_dilation(gt, iterations=3)
    per_slice = stray.sum(axis=(0, 1))
    z = int(np.argmax(per_slice)) if per_slice.any() else int(np.argmax(gt.sum(axis=(0, 1))))
    img = image[:, :, z] if image.ndim == 3 else image
    lo, hi = np.percentile(img, [1, 99])

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax in axes:
        ax.imshow(img.T, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        ax.axis("off")
    axes[0].set_title("Cine")
    for ax, mask, name in ((axes[1], gt[:, :, z], "ground truth"),
                           (axes[2], pred[:, :, z], "prediction")):
        if mask.any():
            ax.imshow(np.ma.masked_where(~mask.T, mask.T), cmap="winter", alpha=0.7,
                      origin="lower")
        ax.set_title(name)
    removed = (pred & ~cleaned)[:, :, z]
    if removed.any():
        axes[2].imshow(np.ma.masked_where(~removed.T, removed.T), cmap="autumn",
                       alpha=0.9, origin="lower")
        axes[2].set_title("prediction (red: removed by cleanup)")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--arm", default="submitted")
    parser.add_argument("--predictions-root", type=Path, default=None)
    parser.add_argument("--min-size", type=int, default=None)
    parser.add_argument("--n-figures", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=None)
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
    min_size = args.min_size if args.min_size is not None else int(
        config.postprocessing.get("min_component_size", 50))
    out_dir = args.output_dir or (config.paths.output_dir / "ablation")

    rows: list[dict[str, object]] = []
    scar_touched = 0

    for name in CINE_VIEWS:
        subproblem = get_subproblem(name)
        gt_dir = config.paths.validation_root / subproblem.validation_relative_path / "anno"
        pred_dir = root / args.arm / name
        if not (gt_dir.is_dir() and pred_dir.is_dir()):
            logging.warning("%s: missing ground truth or predictions, skipped", name)
            continue

        for gt_path in sorted(gt_dir.glob("*.nii.gz")):
            pred_path = pred_dir / gt_path.name
            if not pred_path.exists():
                continue
            gt_image = nib.load(str(gt_path))
            gt = np.asanyarray(gt_image.dataobj).astype(np.int16)
            pred = np.asanyarray(nib.load(str(pred_path)).dataobj).astype(np.int16)
            if pred.shape != gt.shape:
                continue
            spacing = tuple(float(s) for s in gt_image.header.get_zooms()[:3])
            cleaned = structural_cleanup(pred, subproblem, min_size)

            for index, structure in subproblem.foreground_labels.items():
                if structure == "scar":
                    if not np.array_equal(pred == index, cleaned == index):
                        scar_touched += 1
                    continue
                stats = distance_stats(pred == index, gt == index, spacing)
                clean_stats = distance_stats(cleaned == index, gt == index, spacing)
                hd_max, hd_95 = stats["max"], stats["p95"]
                hd_clean = clean_stats["max"]
                distance, size = island_distance(pred == index, gt == index, spacing)
                d_fp, d_miss = stats["pred_to_gt"], stats["gt_to_pred"]
                driver = ("missed" if d_miss == d_miss and d_fp == d_fp and d_miss > d_fp
                          else "false_positive")
                rows.append({
                    "view": name,
                    "case": gt_path.name.removesuffix(".nii.gz"),
                    "structure": structure,
                    "hd_max": round(hd_max, 2) if hd_max == hd_max else "",
                    "hd_95": round(hd_95, 2) if hd_95 == hd_95 else "",
                    "hd_max_after_cleanup": round(hd_clean, 2) if hd_clean == hd_clean else "",
                    "worst_component_distance_mm": round(distance, 2) if distance == distance else "",
                    "worst_component_voxels": size,
                    "pred_to_gt_mm": round(d_fp, 2) if d_fp == d_fp else "",
                    "gt_to_pred_mm": round(d_miss, 2) if d_miss == d_miss else "",
                    "driver": driver,
                })

    if not rows:
        logging.error("no cases scored; check --arm and predictions root")
        return 1

    def column(key: str) -> list[float]:
        return [float(r[key]) for r in rows if r[key] != ""]

    print(f"\nCine Hausdorff, arm '{args.arm}': {len(rows)} structure-case measurements")
    print("=" * 74)
    print(f"  mean maximum Hausdorff        {np.mean(column('hd_max')):8.2f} mm")
    print(f"  mean 95th-percentile          {np.mean(column('hd_95')):8.2f} mm")
    print(f"  mean after structural cleanup {np.mean(column('hd_max_after_cleanup')):8.2f} mm")
    improved = sum(1 for r in rows if r["hd_max"] != "" and r["hd_max_after_cleanup"] != ""
                   and float(r["hd_max_after_cleanup"]) < float(r["hd_max"]) - 0.01)
    worsened = sum(1 for r in rows if r["hd_max"] != "" and r["hd_max_after_cleanup"] != ""
                   and float(r["hd_max_after_cleanup"]) > float(r["hd_max"]) + 0.01)
    print(f"  cleanup improved {improved}, worsened {worsened}, unchanged "
          f"{len(column('hd_max')) - improved - worsened}")
    print(f"  scar masks altered by cleanup: {scar_touched} (expected 0)")

    print("\nWorst 10 measurements by maximum Hausdorff")
    print("-" * 74)
    print(f"  {'view':<10}{'case':<16}{'structure':<12}{'max':>7}{'p95':>7}"
          f"{'clean':>8}{'pred→gt':>9}{'gt→pred':>9}  driver")
    for r in sorted(rows, key=lambda r: -(float(r["hd_max"]) if r["hd_max"] != "" else 0))[:10]:
        print(f"  {r['view']:<10}{r['case']:<16}{r['structure']:<12}"
              f"{r['hd_max']:>7}{r['hd_95']:>7}{r['hd_max_after_cleanup']:>8}"
              f"{r['pred_to_gt_mm']:>9}{r['gt_to_pred_mm']:>9}  {r['driver']}")

    missed = sum(1 for r in rows if r["driver"] == "missed")
    print(f"\n  Hausdorff maximum driven by missed structure in {missed} of {len(rows)} "
          f"measurements,\n  by a false positive in {len(rows) - missed}. Cleanup removes "
          f"components, so it can only\n  affect the latter.")

    gaps = [(float(r["hd_max"]) - float(r["hd_95"]), r) for r in rows
            if r["hd_max"] != "" and r["hd_95"] != ""]
    driven = sum(1 for g, _ in gaps if g > 5.0)
    print(f"\n  {driven} of {len(gaps)} measurements have max exceeding p95 by more than "
          f"5 mm,\n  so the reported distance reflects one extreme voxel rather than the "
          f"boundary\n  quality that p95 describes.")

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"hausdorff_{args.arm}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nPer-case results written to {csv_path}")

    if args.n_figures > 0:
        made = 0
        seen: set[tuple[str, str]] = set()
        for r in sorted(rows, key=lambda r: -(float(r["hd_max"]) if r["hd_max"] != "" else 0)):
            key = (str(r["view"]), str(r["case"]))
            if key in seen:
                continue
            seen.add(key)
            subproblem = get_subproblem(str(r["view"]))
            gt_dir = config.paths.validation_root / subproblem.validation_relative_path
            gt = np.asanyarray(nib.load(str(gt_dir / "anno" / f"{r['case']}.nii.gz")).dataobj)
            image = np.asanyarray(
                nib.load(str(gt_dir / "image" / f"{r['case']}.nii.gz")).dataobj
            ).astype(np.float32)
            pred = np.asanyarray(
                nib.load(str(root / args.arm / r["view"] / f"{r['case']}.nii.gz")).dataobj
            ).astype(np.int16)
            cleaned = structural_cleanup(pred, subproblem, min_size)
            index = next(i for i, n in subproblem.foreground_labels.items()
                         if n == r["structure"])
            title = (f"{r['case']} {r['structure']}: max HD {r['hd_max']} mm, "
                     f"p95 {r['hd_95']} mm, after cleanup {r['hd_max_after_cleanup']} mm")
            if save_figure(image, gt == index, pred == index, cleaned == index,
                           title, out_dir / "figures" / f"hd_{r['case']}_{r['structure']}.png"):
                made += 1
            if made >= args.n_figures:
                break
        print(f"{made} overlay figure(s) written to {out_dir / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
