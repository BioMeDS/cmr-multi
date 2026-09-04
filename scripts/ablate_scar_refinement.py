"""Quantify how much true scar each candidate post-processing rule destroys.

Every rule is applied to the **ground-truth** LGE SAX segmentations. That is the
point of the experiment: if a rule deletes scar that is known to be correct, it is
harmful regardless of how good the network is, and the measurement is not confounded
by model error.

Reported per rule:

* retention -- the fraction of true scar voxels surviving, pooled and per case;
* the distribution of per-case retention, and how many cases are affected at all;
* retention broken down by scar morphology, which identifies *which* scar the rule
  destroys rather than only how much.

Morphology is derived from the annotation itself. For each slice the myocardial wall
is the union of myocardium and scar; a distance transform from the cavity gives an
endocardial distance and one from outside the wall gives an epicardial distance, so
every scar voxel gets a relative transmural position ``r = d_endo / (d_endo +
d_epi)`` running 0 at the endocardium to 1 at the epicardium. A case is transmural
when its scar spans most of that range, subendocardial when it stays in the inner
half, mid-wall otherwise. Patchiness is tracked separately as the number and size of
connected scar components, since a fragment filter targets that rather than location.

Outputs a summary to stdout, a per-case CSV, and overlay figures for the worst
failures.

Example::

    python scripts/ablate_scar_refinement.py
    python scripts/ablate_scar_refinement.py --n-figures 6 --min-size 50
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Callable

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config, ConfigError  # noqa: E402
from src.data.registry import SubProblem, get_subproblem  # noqa: E402
from src.postprocessing.anatomical import enforce_scar_in_myocardium  # noqa: E402
from src.postprocessing.connected_components import remove_small_fragments  # noqa: E402
from src.postprocessing.scar_refinement import refine_scar  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Morphology:
    """Shape descriptors of the true scar in one case."""

    kind: str               # transmural | subendocardial | midwall
    transmural_span: float  # p95(r) - p05(r), 0..1
    outer_reach: float      # p95(r); 1.0 means scar reaches the epicardium
    n_components: int
    median_component_size: int
    patchy: bool            # many small components, what a fragment filter targets


def transmural_position(wall: np.ndarray, cavity: np.ndarray) -> np.ndarray:
    """Relative position across the myocardial wall, 0 endocardium to 1 epicardium.

    Computed slice by slice because short-axis through-plane spacing is much
    coarser than in-plane, which would distort a 3D distance transform.
    Non-wall voxels are NaN.
    """
    position = np.full(wall.shape, np.nan, dtype=float)
    for z in range(wall.shape[2]):
        wall_slice, cavity_slice = wall[:, :, z], cavity[:, :, z]
        if not wall_slice.any() or not cavity_slice.any():
            continue
        d_endo = ndimage.distance_transform_edt(~cavity_slice)
        d_epi = ndimage.distance_transform_edt(cavity_slice | wall_slice)
        total = d_endo + d_epi
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(total > 0, d_endo / total, np.nan)
        position[:, :, z] = np.where(wall_slice, r, np.nan)
    return position


def describe_scar(seg: np.ndarray, subproblem: SubProblem, min_size: int) -> Morphology | None:
    """Classify the true scar in one annotation, or None when it has no scar."""
    labels = {name: index for index, name in subproblem.labels.items()}
    scar = seg == labels["scar"]
    if not scar.any():
        return None
    wall = scar | (seg == labels["lv_myo"])
    cavity = seg == labels["lv_cavity"]

    r = transmural_position(wall, cavity)
    values = r[scar & ~np.isnan(r)]
    if values.size:
        low, high = float(np.percentile(values, 5)), float(np.percentile(values, 95))
    else:
        low, high = float("nan"), float("nan")
    span = high - low if values.size else float("nan")

    labelled, n = ndimage.label(scar)
    sizes = [int(s) for s in np.bincount(labelled.ravel())[1:]] if n else []
    med = int(median(sizes)) if sizes else 0

    if values.size and span >= 0.60 and high >= 0.70:
        kind = "transmural"
    elif values.size and high <= 0.55:
        kind = "subendocardial"
    else:
        kind = "midwall"

    return Morphology(
        kind=kind,
        transmural_span=span,
        outer_reach=high,
        n_components=n,
        median_component_size=med,
        patchy=bool(n >= 5 and med < min_size),
    )


def build_rules(
    subproblem: SubProblem, min_size: int, closing_radius: int
) -> dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
    """Candidate scar rules, each mapping (segmentation, image) to a segmentation."""
    scar_label = {name: index for index, name in subproblem.labels.items()}["scar"]
    myo_label = {name: index for index, name in subproblem.labels.items()}["lv_myo"]

    def nsd(n: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        return lambda seg, image: refine_scar(
            seg, image, subproblem, n_std=n, method="NSD", closing_radius=closing_radius
        )

    def fwhm(seg: np.ndarray, image: np.ndarray) -> np.ndarray:
        return refine_scar(
            seg, image, subproblem, method="FWHM", closing_radius=closing_radius
        )

    def fragment(seg: np.ndarray, image: np.ndarray) -> np.ndarray:
        out = seg.copy()
        kept = remove_small_fragments(seg == scar_label, min_size)
        out[(seg == scar_label) & ~kept] = myo_label
        return out

    def in_myocardium(seg: np.ndarray, image: np.ndarray) -> np.ndarray:
        return enforce_scar_in_myocardium(seg, subproblem)

    def naive_cleanup(seg: np.ndarray, image: np.ndarray) -> np.ndarray:
        return in_myocardium(fragment(seg, image), image)

    return {
        "raw (submitted)": lambda seg, image: seg,
        "2-SD refinement": nsd(2.0),
        "3-SD refinement": nsd(3.0),
        "5-SD refinement": nsd(5.0),
        "FWHM refinement": fwhm,
        f"fragment filter (<{min_size} vox)": fragment,
        "scar-in-myocardium": in_myocardium,
        "naive cleanup (both)": naive_cleanup,
    }


def save_figure(
    image: np.ndarray, gt_scar: np.ndarray, kept: np.ndarray,
    title: str, path: Path,
) -> bool:
    """Overlay retained and removed scar on the slice with the most true scar."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    per_slice = gt_scar.sum(axis=(0, 1))
    if not per_slice.any():
        return False
    z = int(np.argmax(per_slice))
    img, truth, survived = image[:, :, z], gt_scar[:, :, z], kept[:, :, z]
    removed = truth & ~survived

    lo, hi = np.percentile(img, [1, 99])
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax in axes:
        ax.imshow(img.T, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        ax.axis("off")
    axes[0].set_title("LGE")
    axes[1].imshow(np.ma.masked_where(~truth.T, truth.T), cmap="autumn", alpha=0.7,
                   origin="lower")
    axes[1].set_title(f"true scar ({int(truth.sum())} vox)")
    if survived.any():
        axes[2].imshow(np.ma.masked_where(~survived.T, survived.T), cmap="winter",
                       alpha=0.9, origin="lower")
    if removed.any():
        axes[2].imshow(np.ma.masked_where(~removed.T, removed.T), cmap="autumn",
                       alpha=0.5, origin="lower")
    axes[2].set_title("kept (blue) / removed (red)")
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
    parser.add_argument("--min-size", type=int, default=None,
                        help="fragment-filter threshold (default: config)")
    parser.add_argument("--closing-radius", type=int, default=None,
                        help="morphological closing iterations (default: config)")
    parser.add_argument("--n-figures", type=int, default=4,
                        help="overlay figures for the worst failures (0 disables)")
    parser.add_argument("--figure-rule", default="5-SD refinement",
                        help="rule to illustrate (default: 5-SD refinement)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="default: <output_dir>/ablation")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    try:
        config = Config.from_yaml(args.config)
    except (ConfigError, FileNotFoundError) as exc:
        logging.error("%s", exc)
        return 2

    postprocessing = config.postprocessing
    min_size = args.min_size if args.min_size is not None else int(
        postprocessing.get("min_component_size", 50))
    closing = args.closing_radius if args.closing_radius is not None else int(
        postprocessing.get("scar_refinement", {}).get("morph_closing_radius", 1))
    out_dir = args.output_dir or (config.paths.output_dir / "ablation")

    subproblem = get_subproblem("lge_sax")
    scar_label = {name: index for index, name in subproblem.labels.items()}["scar"]
    anno_dir = config.paths.data_root / subproblem.relative_path / "anno"
    image_dir = config.paths.data_root / subproblem.relative_path / "image"
    if not anno_dir.is_dir():
        logging.error("annotations not found: %s", anno_dir)
        return 2

    rules = build_rules(subproblem, min_size, closing)
    per_case: list[dict[str, object]] = []
    n_total = n_with_scar = 0

    for anno_path in sorted(anno_dir.glob("*.nii.gz")):
        n_total += 1
        seg = np.asanyarray(nib.load(str(anno_path)).dataobj).astype(np.int16)
        truth = seg == scar_label
        if not truth.any():
            continue
        image_path = image_dir / anno_path.name
        if not image_path.exists():
            logging.warning("%s: no matching image, skipped", anno_path.name)
            continue
        image = np.asanyarray(nib.load(str(image_path)).dataobj).astype(np.float32)
        if image.shape != seg.shape:
            logging.warning("%s: image/annotation shape mismatch, skipped", anno_path.name)
            continue
        n_with_scar += 1

        morphology = describe_scar(seg, subproblem, min_size)
        row: dict[str, object] = {
            "case": anno_path.name.removesuffix(".nii.gz"),
            "true_scar_voxels": int(truth.sum()),
            "morphology": morphology.kind if morphology else "none",
            "transmural_span": round(morphology.transmural_span, 3) if morphology else "",
            "outer_reach": round(morphology.outer_reach, 3) if morphology else "",
            "n_components": morphology.n_components if morphology else 0,
            "median_component_size": morphology.median_component_size if morphology else 0,
            "patchy": morphology.patchy if morphology else False,
        }
        for name, rule in rules.items():
            kept = (rule(seg, image) == scar_label) & truth
            row[name] = float(kept.sum()) / float(truth.sum())
        per_case.append(row)

    if not per_case:
        logging.error("no cases with scar found under %s", anno_dir)
        return 1

    # --- aggregate -------------------------------------------------------
    label_width = max(len(n) for n in rules) + 2
    print(f"\nGround-truth LGE SAX: {n_total} cases, {n_with_scar} containing scar")
    print(f"fragment threshold {min_size} voxels, closing radius {closing}\n")
    print("Scar retained after each rule")
    print("=" * (label_width + 58))
    print("rule".ljust(label_width)
          + "pooled".rjust(9) + "mean".rjust(9) + "median".rjust(9)
          + "min".rjust(8) + "max".rjust(8) + "cases hit".rjust(11))
    print("-" * (label_width + 58))

    total_scar = sum(int(r["true_scar_voxels"]) for r in per_case)
    for name in rules:
        fractions = [float(r[name]) for r in per_case]
        pooled = sum(float(r[name]) * int(r["true_scar_voxels"]) for r in per_case) / total_scar
        # Exact integer ratios, so no tolerance: any loss at all counts.
        affected = sum(1 for f in fractions if f < 1.0)
        print(name.ljust(label_width)
              + f"{pooled:8.1%}" + f"{np.mean(fractions):9.1%}"
              + f"{np.median(fractions):9.1%}" + f"{min(fractions):8.1%}"
              + f"{max(fractions):8.1%}" + f"{affected:>7}/{len(fractions)}")

    # --- failure mode by morphology --------------------------------------
    print("\nRetention by scar morphology (pooled within group)")
    print("=" * (label_width + 58))
    groups: dict[str, list[dict[str, object]]] = {}
    for row in per_case:
        groups.setdefault(str(row["morphology"]), []).append(row)
    header = "".join(f"{k} (n={len(v)})".rjust(22) for k, v in sorted(groups.items()))
    print("rule".ljust(label_width) + header)
    print("-" * (label_width + 22 * len(groups)))
    for name in rules:
        cells = ""
        for _, rows in sorted(groups.items()):
            scar_sum = sum(int(r["true_scar_voxels"]) for r in rows)
            pooled = sum(float(r[name]) * int(r["true_scar_voxels"]) for r in rows) / scar_sum
            cells += f"{pooled:.1%}".rjust(22)
        print(name.ljust(label_width) + cells)

    patchy = [r for r in per_case if r["patchy"]]
    if patchy:
        name = f"fragment filter (<{min_size} vox)"
        pooled = (sum(float(r[name]) * int(r["true_scar_voxels"]) for r in patchy)
                  / sum(int(r["true_scar_voxels"]) for r in patchy))
        print(f"\n  {len(patchy)} case(s) have patchy scar (>=5 components, median "
              f"< {min_size} voxels);\n  the fragment filter retains {pooled:.1%} of "
              f"their scar.")

    # --- per-case CSV ----------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "scar_refinement_per_case.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_case[0].keys()))
        writer.writeheader()
        writer.writerows(per_case)
    print(f"\nPer-case retention written to {csv_path}")

    # --- figures for the worst failures ----------------------------------
    if args.n_figures > 0:
        rule_name = args.figure_rule
        if rule_name not in rules:
            logging.warning("unknown --figure-rule %r; skipping figures", rule_name)
            return 0
        worst = sorted(per_case, key=lambda r: float(r[rule_name]))[: args.n_figures]
        made = 0
        for row in worst:
            case = str(row["case"])
            seg = np.asanyarray(nib.load(str(anno_dir / f"{case}.nii.gz")).dataobj).astype(np.int16)
            image = np.asanyarray(nib.load(str(image_dir / f"{case}.nii.gz")).dataobj).astype(np.float32)
            truth = seg == scar_label
            kept = (rules[rule_name](seg, image) == scar_label) & truth
            title = (f"{case} — {rule_name}: {float(row[rule_name]):.1%} of true scar kept "
                     f"({row['morphology']}, {row['n_components']} component(s))")
            if save_figure(image, truth, kept, title, out_dir / "figures" / f"{case}.png"):
                made += 1
        if made:
            print(f"{made} overlay figure(s) written to {out_dir / 'figures'}")
        else:
            print("figures skipped (matplotlib unavailable)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
