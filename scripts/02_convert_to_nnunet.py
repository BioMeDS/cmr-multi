"""Convert all (or one) CMR-MULTI sub-problems to nnU-Net v2 raw format.

Validates the output afterwards: imagesTr/labelsTr counts must match and the
dataset.json labels must equal the registry definition.

Usage:
    python scripts/02_convert_to_nnunet.py --config configs/default.yaml
    python scripts/02_convert_to_nnunet.py --config configs/default.yaml --subproblem lge_ras
    python scripts/02_convert_to_nnunet.py --config configs/default.yaml --make-splits
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config  # noqa: E402
from src.data.converter import NNUNetConverter  # noqa: E402
from src.data.metadata_parser import parse_subproblem  # noqa: E402
from src.data.registry import REGISTRY, get_subproblem  # noqa: E402
from src.data.splitter import write_splits  # noqa: E402
from src.utils.io import load_json  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402


def _validate(cfg: Config, name: str) -> bool:
    sp = get_subproblem(name)
    task_dir = cfg.paths.nnunet_raw_data / sp.task_name
    images = sorted((task_dir / "imagesTr").glob("*_0000.nii.gz"))
    labels = sorted((task_dir / "labelsTr").glob("*.nii.gz"))
    ok = len(images) == len(labels) and len(images) > 0
    dj = load_json(task_dir / "dataset.json")
    labels_ok = dj.get("labels") == sp.labels_index_to_name()
    print(f"  [{name}] images={len(images)} labels={len(labels)} "
          f"paired={'OK' if ok else 'MISMATCH'} labels_json={'OK' if labels_ok else 'MISMATCH'}")
    return ok and labels_ok


def _strata_for(cfg: Config, name: str) -> list[int] | None:
    """Bin clinical values into integer strata for stratified folds, if any."""
    sp = get_subproblem(name)
    if not sp.clinical_column:
        return None
    records = parse_subproblem(cfg, sp)
    vals = [r.clinical_value for r in records]
    if all(v is None for v in vals):
        return None
    # Quartile bins; None -> its own bin.
    import numpy as np
    present = np.array([v for v in vals if v is not None])
    edges = np.quantile(present, [0.25, 0.5, 0.75]) if len(present) >= 4 else []
    strata = [int(np.digitize(v, edges)) if v is not None else -1 for v in vals]
    return strata


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CMR-MULTI to nnU-Net raw.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--subproblem", default=None, help="Convert one; default all.")
    parser.add_argument("--all", action="store_true",
                        help="Convert every sub-problem (default behaviour; accepted for symmetry).")
    parser.add_argument("--make-splits", action="store_true",
                        help="Also write splits_final.pkl (stratified when possible).")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    setup_logging(log_file=cfg.paths.logs_dir / "02_convert.log")
    converter = NNUNetConverter(cfg)

    names = [args.subproblem] if args.subproblem else list(REGISTRY)
    print(f"Converting {len(names)} sub-problem(s) -> {cfg.paths.nnunet_raw_data}")

    results = []
    for name in names:
        sp = get_subproblem(name)
        results.append(converter.convert(sp))

    print("\n=== Conversion summary ===")
    for r in results:
        flag = "OK" if r.ok else "CHECK"
        print(f"  [{flag}] {r.sub_problem}: {r.n_images_written} imgs / "
              f"{r.n_labels_written} lbls, {len(r.skipped)} skipped")

    print("\n=== Validation ===")
    all_ok = all(_validate(cfg, n) for n in names)

    if args.make_splits:
        print("\n=== Splits ===")
        for name in names:
            try:
                write_splits(cfg, get_subproblem(name), strata=_strata_for(cfg, name))
            except Exception as exc:
                print(f"  [{name}] split failed: {exc}")

    print(f"\nDone. {'ALL OK' if all_ok else 'SOME ISSUES — see above'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
