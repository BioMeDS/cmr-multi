"""Package a self-contained Docker submission (nnU-Net v1 / MedNeXt).

Copies the trained MedNeXt results tree for each sub-problem into
``docker/models/`` (mirroring the v1 ``RESULTS_FOLDER`` layout) so the Dockerfile
can bake them into the image, then prints the build/run commands. Only the
inference essentials are copied: ``plans.pkl`` and each fold's
``{checkpoint}.model`` (+ ``.model.pkl``).

Usage:
    python scripts/06_package_submission.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config  # noqa: E402
from src.data.registry import REGISTRY  # noqa: E402
from src.training.trainer import SubProblemTrainer  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402


def _copy_model(cfg: Config, dest_root: Path, sp, trainer: SubProblemTrainer) -> bool:
    """Copy one sub-problem's trained v1 model into the submission tree.

    Source: ``<results>/nnUNet/<cfg>/<task>/<trainer>__<plans>/``
    Dest mirrors the same relative path so RESULTS_FOLDER can point at it.
    """
    rel = Path("nnUNet") / trainer.configuration / sp.task_name \
        / f"{trainer.final_trainer}__{trainer.plans}"
    src = cfg.paths.results_folder / rel
    if not src.exists():
        print(f"  [{sp.name}] MISSING results: {src}")
        return False

    dest = dest_root / rel
    dest.mkdir(parents=True, exist_ok=True)
    if (src / "plans.pkl").exists():
        shutil.copy2(src / "plans.pkl", dest / "plans.pkl")
    n_folds = 0
    for fold_dir in sorted(src.glob("fold_*")):
        model = fold_dir / f"{trainer.checkpoint_name}.model"
        if model.exists():
            (dest / fold_dir.name).mkdir(exist_ok=True)
            shutil.copy2(model, dest / fold_dir.name / model.name)
            pkl = fold_dir / f"{trainer.checkpoint_name}.model.pkl"
            if pkl.exists():
                shutil.copy2(pkl, dest / fold_dir.name / pkl.name)
            n_folds += 1
    print(f"  [{sp.name}] copied {n_folds} fold checkpoint(s) -> {dest}")
    return n_folds > 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Package CMR-MULTI Docker submission.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()

    setup_logging()
    cfg = Config.from_yaml(args.config, validate=False)
    cfg.paths.validate(create_outputs=False)

    docker_dir = cfg.paths.project_root / "docker"
    models_dir = docker_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Packaging models into {models_dir}")
    n_ok = 0
    for name, sp in REGISTRY.items():
        trainer = SubProblemTrainer(cfg, sp)
        if _copy_model(cfg, models_dir, sp, trainer):
            n_ok += 1

    print(f"\nPackaged {n_ok}/{len(REGISTRY)} sub-problem models.")
    print("\nNext steps:")
    print(f"  cd \"{docker_dir}\"")
    print("  docker build -t cmr-multi-submission -f Dockerfile ..")
    print("  docker run --gpus all -v /path/to/input:/input -v /path/to/output:/output "
          "cmr-multi-submission")
    if n_ok == 0:
        print("\n  (No trained models found yet — run training first.)")


if __name__ == "__main__":
    main()
