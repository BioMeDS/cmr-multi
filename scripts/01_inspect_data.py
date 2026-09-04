"""Inspect the raw CMR-MULTI data for every sub-problem.

Prints case counts, image/annotation shapes, voxel spacings, intensity stats,
and the unique label values actually present — then flags mismatches. This is
the ground-truth check that informs converter settings (e.g. CINE reshaping).

Usage:
    python scripts/01_inspect_data.py --config configs/default.yaml
    python scripts/01_inspect_data.py --config configs/default.yaml --subproblem cine_sax --max-cases 5
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

# Make 'src' importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config  # noqa: E402
from src.data.metadata_parser import parse_subproblem  # noqa: E402
from src.data.registry import REGISTRY, get_subproblem  # noqa: E402
from src.utils.io import get_spacing, load_nifti  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402


def _fmt(values: tuple[float, ...]) -> str:
    return "(" + ", ".join(f"{v:.3f}" for v in values) + ")"


def inspect_subproblem(cfg: Config, name: str, max_cases: int | None) -> None:
    sp = get_subproblem(name)
    print("\n" + "=" * 78)
    print(f"SUB-PROBLEM: {sp.name}  (Dataset{sp.dataset_id}, task {sp.task}, "
          f"{sp.sequence.upper()} {sp.view})")
    print(f"  expected labels: {dict(sp.labels)}  -> {sp.n_channels_out} channels")
    print("=" * 78)

    records = parse_subproblem(cfg, sp)
    print(f"  cases parsed: {len(records)}")
    if not records:
        print("  !! no cases — check workbook/paths")
        return

    n_missing_anno = sum(not r.anno_path.exists() for r in records)
    if n_missing_anno:
        print(f"  !! {n_missing_anno} cases missing annotation files")

    img_shapes: Counter = Counter()
    anno_shapes: Counter = Counter()
    label_union: set[int] = set()
    mismatches: list[str] = []
    intens: list[tuple[float, float, float, float]] = []
    clinical_vals = [r.clinical_value for r in records if r.clinical_value is not None]

    sample = records if max_cases is None else records[:max_cases]
    for rec in sample:
        try:
            img = load_nifti(rec.image_path)
            iarr = np.asanyarray(img.dataobj)
            img_shapes[iarr.shape] += 1
            intens.append((float(iarr.min()), float(iarr.max()),
                           float(iarr.mean()), float(iarr.std())))
            if rec.anno_path.exists():
                lbl = load_nifti(rec.anno_path)
                larr = np.asanyarray(lbl.dataobj)
                anno_shapes[larr.shape] += 1
                label_union.update(int(v) for v in np.unique(larr))
                if iarr.shape != larr.shape:
                    mismatches.append(f"{rec.case_id}: img{iarr.shape} != anno{larr.shape}")
        except Exception as exc:
            print(f"  !! {rec.case_id}: failed to read ({exc})")

    print(f"  --- inspected {len(sample)} case(s) ---")
    print(f"  image shapes : {dict(img_shapes)}")
    print(f"  anno  shapes : {dict(anno_shapes)}")
    # report spacing/intensity from the first readable case
    first = load_nifti(sample[0].image_path)
    print(f"  spacing (1st): {_fmt(get_spacing(first))}")
    if intens:
        arr = np.array(intens)
        print(f"  intensity    : min={arr[:,0].min():.2f} max={arr[:,1].max():.2f} "
              f"mean={arr[:,2].mean():.2f} std={arr[:,3].mean():.2f}")
    print(f"  label values found : {sorted(label_union)}  (expected {sorted(sp.labels)})")
    unexpected = label_union - set(sp.labels)
    if unexpected:
        print(f"  !! UNEXPECTED labels: {sorted(unexpected)}")
    if mismatches:
        print(f"  !! shape mismatches ({len(mismatches)}):")
        for m in mismatches[:10]:
            print(f"       {m}")
    if clinical_vals and sp.clinical_column:
        cv = np.array(clinical_vals)
        print(f"  {sp.clinical_column}: n={len(cv)} mean={cv.mean():.3f} "
              f"min={cv.min():.3f} max={cv.max():.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect CMR-MULTI raw data.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--subproblem", default=None, help="Inspect one; default all.")
    parser.add_argument("--max-cases", type=int, default=None,
                        help="Limit cases read per sub-problem (faster).")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config, validate=False)
    setup_logging(log_file=cfg.paths.logs_dir / "01_inspect.log")
    cfg.paths.validate(create_outputs=False)

    names = [args.subproblem] if args.subproblem else list(REGISTRY)
    for name in names:
        inspect_subproblem(cfg, name, args.max_cases)
    print("\nDone.")


if __name__ == "__main__":
    main()
