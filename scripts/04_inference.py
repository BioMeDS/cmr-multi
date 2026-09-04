"""Run inference on a folder of images.

Usage:
    python scripts/04_inference.py --config configs/default.yaml \
        --input_dir X:/data/val --output_dir X:/outputs/val_preds
    python scripts/04_inference.py --config configs/default.yaml \
        --subproblem cine_sax --input_dir ... --output_dir ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config  # noqa: E402
from src.data.registry import REGISTRY  # noqa: E402
from src.inference.predictor import Predictor  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CMR-MULTI inference.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--subproblem", default=None,
                        choices=sorted(REGISTRY) + ["all"],
                        help="Force a specialist; default routes per file.")
    parser.add_argument("--no-postprocess", action="store_true")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    setup_logging(log_file=cfg.paths.logs_dir / "inference.log")

    predictor = Predictor(cfg)
    results = predictor.predict_folder(
        args.input_dir, args.output_dir,
        subproblem=args.subproblem, postprocess=not args.no_postprocess,
    )
    total = sum(len(v) for v in results.values())
    print(f"\nPredicted {total} volumes across {len(results)} sub-problem(s):")
    for name, paths in results.items():
        print(f"  {name}: {len(paths)}")


if __name__ == "__main__":
    main()
