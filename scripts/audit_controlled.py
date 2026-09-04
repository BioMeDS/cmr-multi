"""Check that a backbone comparison is actually controlled.

Resolves every setting that affects training for two or more arms and reports
which differ. Anything differing beyond the network architecture is a confound:
the result cannot then be attributed to the backbone alone.

This exists because the difference is easy to miss. The MedNeXt trainers inherit
``nnUNetTrainerV2_Optim_and_LR``, which silently replaces nnU-Net's SGD at lr
1e-2 with AdamW at lr 1e-3. Comparing MedNeXt against stock nnU-Net therefore
changes architecture *and* optimisation at once; the ``adamw`` arm (nnU-Net
architecture, MedNeXt optimiser) separates them.

Examples::

    python scripts/audit_controlled.py
    python scripts/audit_controlled.py --subproblem lge_ras --arms mednext adamw
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import join, load_pickle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nnunet_mednext  # noqa: E402
from nnunet_mednext.training.model_restore import recursive_find_python_class  # noqa: E402

from src.config import Config, ConfigError  # noqa: E402
from src.data.registry import ALL_NAMES, get_subproblem  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
_SEARCH = [join(nnunet_mednext.__path__[0], "training", "network_training")]
_PACKAGE = "nnunet_mednext.training.network_training"

#: Differences inherent to swapping architecture, rather than confounds.
ARCHITECTURAL = frozenset(
    {"network class", "params (M)", "pool_op_kernel_sizes", "ds_scales"}
)


def resolve(trainer_name: str, plans_file: Path, dataset_dir: Path) -> dict[str, object]:
    """Instantiate a trainer and read back every setting that affects training."""
    cls = recursive_find_python_class(_SEARCH, trainer_name, current_module=_PACKAGE)
    if cls is None:
        raise SystemExit(f"trainer class not found: {trainer_name}")
    trainer = cls(str(plans_file), 0, output_folder="/tmp/audit_controlled",
                  dataset_directory=str(dataset_dir), batch_dice=True, stage=0,
                  unpack_data=False, deterministic=False, fp16=True)
    trainer.process_plans(load_pickle(str(plans_file)))
    trainer.setup_DA_params()
    trainer.initialize_network()
    trainer.initialize_optimizer_and_scheduler()
    augmentation = trainer.data_aug_params
    return {
        "network class": type(trainer.network).__name__,
        "conv_op": trainer.network.conv_op.__name__,
        "params (M)": round(sum(p.numel() for p in trainer.network.parameters()) / 1e6, 2),
        "patch_size": str(tuple(trainer.patch_size)),
        "batch_size": int(trainer.batch_size),
        "num_classes": trainer.num_classes,
        "num_input_channels": trainer.num_input_channels,
        "oversample_fg_pct": trainer.oversample_foreground_percent,
        "max_num_epochs": trainer.max_num_epochs,
        "num_batches_per_epoch": trainer.num_batches_per_epoch,
        "num_val_batches_per_epoch": trainer.num_val_batches_per_epoch,
        "optimizer": type(trainer.optimizer).__name__,
        "initial_lr": trainer.initial_lr,
        "weight_decay": trainer.weight_decay,
        "lr_scheduler": type(trainer.lr_scheduler).__name__ if trainer.lr_scheduler else "None",
        "pool_op_kernel_sizes": str(trainer.net_num_pool_op_kernel_sizes),
        "ds_scales": str([list(np.round(s, 4)) for s in trainer.deep_supervision_scales]),
        "do_mirror": augmentation.get("do_mirror"),
        "mirror_axes": str(augmentation.get("mirror_axes")),
        "rotation_x": str(tuple(round(v, 3) for v in augmentation.get("rotation_x", ()))),
        "scale_range": str(augmentation.get("scale_range")),
        "do_elastic": augmentation.get("do_elastic"),
        "gamma_range": str(augmentation.get("gamma_range")),
        "p_gamma": augmentation.get("p_gamma"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--subproblem", choices=ALL_NAMES, default="lge_2ch",
                        help="sub-problem whose plans are used (default: lge_2ch)")
    parser.add_argument("--arms", nargs="+", default=["nnunet", "adamw", "mednext"],
                        metavar="ARM", help="arms to compare (default: all three)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    try:
        config = Config.from_yaml(args.config)
    except (ConfigError, FileNotFoundError) as exc:
        logging.error("%s", exc)
        return 2

    subproblem = get_subproblem(args.subproblem)
    suffix = "2D" if subproblem.configuration == "2d" else "3D"
    dataset_dir = config.paths.nnunet_preprocessed / subproblem.task_name
    plans_file = dataset_dir / f"{config.plans_identifier}_plans_{suffix}.pkl"
    if not plans_file.is_file():
        logging.error("plans file not found: %s", plans_file)
        return 2

    # The MedNeXt trainers read their epoch budget from the environment; set it
    # so max_num_epochs reflects the configured value rather than the default.
    os.environ.setdefault(
        "MEDNEXT_MAX_EPOCHS", str(config.max_epochs_for(subproblem.configuration))
    )

    arms_config = config.mednext.get("arms", {})
    resolved: list[tuple[str, str, dict[str, object]]] = []
    for arm in args.arms:
        if arm not in arms_config:
            logging.error("unknown arm '%s'; declared: %s", arm, sorted(arms_config))
            return 2
        trainer_name = arms_config[arm].get(subproblem.configuration)
        if trainer_name is None:
            logging.info("arm '%s' declares no trainer for %s; skipping",
                         arm, subproblem.configuration)
            continue
        resolved.append((arm, trainer_name, resolve(trainer_name, plans_file, dataset_dir)))

    if len(resolved) < 2:
        logging.error("need at least two arms covering %s to compare",
                      subproblem.configuration)
        return 2

    keys = list(resolved[0][2].keys())
    label_width = max(len(k) for k in keys) + 2
    column = max(max(len(a) for a, _, _ in resolved), 20) + 2

    print(f"sub-problem: {subproblem.name} ({subproblem.configuration})\n")
    print("".ljust(label_width) + "".join(a.ljust(column) for a, _, _ in resolved))
    print("".ljust(label_width) + "".join(t[:column - 2].ljust(column)
                                          for _, t, _ in resolved))
    print("-" * (label_width + column * len(resolved)))

    confounds: list[tuple[str, list[str]]] = []
    architectural: list[tuple[str, list[str]]] = []
    for key in keys:
        values = [str(cfg[key]) for _, _, cfg in resolved]
        differs = len(set(values)) > 1
        print(key.ljust(label_width)
              + "".join(v[:column - 2].ljust(column) for v in values)
              + ("  <-- DIFFERS" if differs else ""))
        if differs:
            (architectural if key in ARCHITECTURAL else confounds).append((key, values))

    print("\n" + "=" * 70)
    if architectural:
        print("Architectural differences (expected when swapping backbone):")
        for key, values in architectural:
            print(f"  {key}: {' | '.join(v[:40] for v in values)}")
    if confounds:
        print("\nCONFOUNDS -- differ beyond architecture:")
        for key, values in confounds:
            print(f"  {key}: {' | '.join(values)}")
        print("\nA result across these arms cannot be attributed to the backbone")
        print("alone. Include an arm that isolates each confounding factor.")
    else:
        print("\nNo confounds: these arms differ only in architecture.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
