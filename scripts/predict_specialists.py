"""Run validation inference for one backbone arm.

Predictions are written to ``<output_dir>/predictions/<arm>/<subproblem>/`` so
arms never overwrite one another and ``scripts/compare_backbones.py`` can score
them side by side.

The arm also selects which weights are loaded, so inference always matches what
was trained. Folds can be restricted to keep ensemble sizes comparable: scoring
a 5-fold ensemble against a 3-fold one understates the smaller arm.

Examples::

    # Long-axis views, MedNeXt arm, folds from the config
    python scripts/predict_specialists.py --arm mednext \
        --subproblems cine_2ch cine_4ch lge_2ch lge_4ch lge_ras

    # Matched 3-fold ensembles for a fair comparison
    python scripts/predict_specialists.py --arm mednext --folds 0 1 2
    python scripts/predict_specialists.py --arm nnunet  --folds 0 1 2
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config, ConfigError  # noqa: E402
from src.data.registry import ALL_NAMES, get_subproblem  # noqa: E402
from src.inference.predictor import Predictor  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--arm", default="mednext",
                        help="backbone arm from 'mednext.arms' (default: mednext)")
    parser.add_argument("--subproblems", nargs="+", choices=ALL_NAMES,
                        default=list(ALL_NAMES), metavar="NAME")
    parser.add_argument("--folds", nargs="+", type=int, default=None, metavar="N",
                        help="folds to ensemble (default: inference.use_folds)")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="override <output_dir>/predictions")
    parser.add_argument("--no-postprocess", action="store_true",
                        help="write raw network output without post-processing")
    parser.add_argument("--gpu", type=int, default=None,
                        help="CUDA device index; sets CUDA_VISIBLE_DEVICES")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    if args.gpu is not None:
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    try:
        config = Config.from_yaml(args.config)
    except (ConfigError, FileNotFoundError) as exc:
        logging.error("%s", exc)
        return 2
    if config.paths.validation_root is None:
        logging.error("paths.validation_root is not set in %s", args.config)
        return 2

    try:
        predictor = Predictor(config, arm=args.arm, folds=args.folds)
    except KeyError as exc:
        logging.error("%s", exc.args[0] if exc.args else exc)
        return 2

    output_root = args.output_root or (config.paths.output_dir / "predictions")
    failures = 0

    for name in args.subproblems:
        subproblem = get_subproblem(name)
        trainer_name = predictor._trainer(subproblem).final_trainer
        image_dir = (config.paths.validation_root
                     / subproblem.validation_relative_path / "image")
        if not image_dir.is_dir():
            logging.warning("%s: no validation images at %s", name, image_dir)
            continue
        files = sorted(image_dir.glob("*.nii.gz"))
        if not files:
            logging.warning("%s: no .nii.gz files in %s", name, image_dir)
            continue

        destination = output_root / args.arm / name
        logging.info("%s: %d case(s) -> %s  [%s, folds %s]",
                     name, len(files), destination, trainer_name, predictor.folds)
        written = predictor.predict_subproblem(
            subproblem, files, destination, postprocess=not args.no_postprocess
        )
        if len(written) != len(files):
            logging.error("%s: wrote %d/%d masks", name, len(written), len(files))
            failures += 1

    logging.info("done (%d sub-problem(s) with failures)", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
