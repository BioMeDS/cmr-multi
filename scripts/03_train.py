"""Train CMR-MULTI specialists via nnU-Net.

Usage:
    python scripts/03_train.py --config configs/default.yaml --subproblem cine_sax --fold 0
    python scripts/03_train.py --config configs/default.yaml --subproblem cine_sax   # all folds
    python scripts/03_train.py --config configs/default.yaml --all                   # everything
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config  # noqa: E402
from src.data.registry import REGISTRY  # noqa: E402
from src.training.runner import TrainingRunner  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CMR-MULTI specialists.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--subproblem", default=None, choices=sorted(REGISTRY),
                        help="Train a single sub-problem.")
    parser.add_argument("--fold", type=int, default=None, help="Train one fold (default all).")
    parser.add_argument("--all", action="store_true", help="Train every sub-problem.")
    args = parser.parse_args()

    if not args.all and not args.subproblem:
        parser.error("Specify --subproblem NAME or --all.")

    cfg = Config.from_yaml(args.config)
    setup_logging(log_file=cfg.paths.logs_dir / "train_orchestration.log")
    runner = TrainingRunner(cfg)

    if args.all:
        report = runner.run_all(fold=args.fold)
    else:
        report = runner.run_one(args.subproblem, fold=args.fold)
    print(report.summary())

    print("\n" + "=" * 50)
    print("Training has been finished!")
    print("=" * 50)


if __name__ == "__main__":
    main()
