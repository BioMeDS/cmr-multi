"""Train the per-view specialists.

Replaces the machine-specific shell workers: paths come from the config file
(environment-expanded), sub-problems from the registry, and the backbone from
the selected arm.

Examples::

    # Every sub-problem the MedNeXt arm covers, folds from the config
    python scripts/train_specialists.py --arm mednext

    # Long-axis views only, first three folds, on GPU 0
    python scripts/train_specialists.py --arm mednext --gpu 0 --folds 0 1 2 \
        --subproblems lge_2ch lge_4ch lge_ras

    # Second worker on the other GPU, walking the queue backwards
    python scripts/train_specialists.py --arm adamw --gpu 1 --reverse

    # Show what would run, touching nothing
    python scripts/train_specialists.py --arm mednext --dry-run
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

# Allow running as a plain script from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config, ConfigError  # noqa: E402
from src.data.registry import ALL_NAMES  # noqa: E402
from src.training import SpecialistTrainer  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"pipeline config (default: {DEFAULT_CONFIG.name})")
    parser.add_argument("--arm", default="mednext",
                        help="backbone arm from 'mednext.arms' (default: mednext)")
    parser.add_argument("--subproblems", nargs="+", metavar="NAME",
                        choices=ALL_NAMES, default=None,
                        help=f"sub-problems to train (default: all). One of: {', '.join(ALL_NAMES)}")
    parser.add_argument("--folds", nargs="+", type=int, metavar="N", default=None,
                        help="folds to train (default: training.n_folds from config)")
    parser.add_argument("--gpu", type=int, default=None,
                        help="CUDA device index; sets CUDA_VISIBLE_DEVICES")
    parser.add_argument("--max-epochs", type=int, default=None, metavar="N",
                        help="override the config epoch budget (use a small value "
                             "with --results-dir for a smoke test)")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="override paths.results_folder, e.g. to trial a run "
                             "without touching the real results tree")
    parser.add_argument("--reverse", action="store_true",
                        help="walk the queue backwards, for a second worker")
    parser.add_argument("--retrain-completed", action="store_true",
                        help="retrain folds that already have a final checkpoint")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the planned jobs and exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        config = Config.from_yaml(args.config)
    except (ConfigError, FileNotFoundError) as exc:
        logging.error("%s", exc)
        return 2

    if args.results_dir is not None:
        config = replace(
            config, paths=replace(config.paths, results_folder=args.results_dir)
        )
        config.paths.validate()

    try:
        trainer = SpecialistTrainer(config, arm=args.arm)
    except KeyError as exc:
        logging.error("%s", exc.args[0] if exc.args else exc)
        return 2

    jobs = trainer.plan(args.subproblems, args.folds, reverse=args.reverse)
    if args.max_epochs is not None:
        jobs = [replace(job, max_epochs=args.max_epochs) for job in jobs]

    if not jobs:
        logging.error(
            "no jobs: arm '%s' declares no trainer for the selected sub-problems",
            args.arm,
        )
        return 1

    pending = [j for j in jobs
               if args.retrain_completed
               or not trainer.is_complete(j.subproblem, j.trainer, j.fold)]

    logging.info("arm=%s  jobs=%d  pending=%d  results=%s",
                 args.arm, len(jobs), len(pending), config.paths.results_folder)

    if args.dry_run:
        for job in jobs:
            done = trainer.is_complete(job.subproblem, job.trainer, job.fold)
            data = "" if trainer.has_preprocessed_data(job.subproblem) else "  NO DATA"
            print(f"  [{'done' if done else 'todo'}] {job}"
                  f"  epochs={job.max_epochs}{data}")
        return 0

    # Fail before any GPU work if the output tree is not writable.
    trainer.check_writable()

    counts = trainer.run_all(jobs, gpu=args.gpu,
                             skip_completed=not args.retrain_completed)
    logging.info("finished: %s", "  ".join(f"{k}={v}" for k, v in counts.items()))
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
