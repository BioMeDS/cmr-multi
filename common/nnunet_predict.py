# ============================================================================
# common/nnunet_predict.py
#
# Purpose:
#   In-process nnU-Net inference using nnUNetPredictor, with 5-fold softmax
#   ensembling and built-in mirroring TTA. Used by task*/predict.py AND by the
#   Docker entrypoint (so behaviour is identical in dev and submission).
#
# Inputs:   a trained model folder (nnUNet_results/<Dataset>/<trainer>__<plans>__<cfg>),
#           an input folder of *_0000.nii.gz, an output folder.
# Outputs:  predicted label NIfTIs in the output folder (same geometry as input).
# Pipeline: milestone 4 + docker.
# ============================================================================
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import torch

from .config import Config
from .nnunet_run import nnunet_config_for, _resenc_plans_name, planner_name, setup_env


def model_folder(cfg: Config, dataset: str, trainer: str, configuration: Optional[str] = None,
                 plans: Optional[str] = None) -> Path:
    """nnUNet_results/<Dataset>/<trainer>__<plans>__<config>."""
    conf = configuration or nnunet_config_for(cfg, dataset)
    plans = plans or _resenc_plans_name(planner_name(cfg))
    return cfg.nnunet_results / dataset / f"{trainer}__{plans}__{conf}"


def make_predictor(device: str = "cuda", tta: bool = True,
                   tile_step_size: float = 0.5) -> "object":
    """Construct an nnUNetPredictor with mirroring TTA (on by default)."""
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    dev = torch.device(device)
    return nnUNetPredictor(
        tile_step_size=tile_step_size,
        use_gaussian=True,
        use_mirroring=tta,                       # built-in mirroring TTA
        perform_everything_on_device=(dev.type == "cuda"),
        device=dev,
        verbose=False,
        allow_tqdm=False,
    )


def predict_folder(cfg: Config, dataset: str, input_dir: Path, output_dir: Path,
                   trainer: str, folds: Sequence = (0, 1, 2, 3, 4), tta: bool = True,
                   device: str = "cuda", checkpoint: str = "checkpoint_final.pth",
                   configuration: Optional[str] = None,
                   save_probabilities: bool = False,
                   num_processes: int = 2) -> Path:
    """
    Predict a folder of *_0000.nii.gz with a 5-fold ensemble + mirroring TTA.

    `folds` may be a subset (e.g. (0,) for a single-fold smoke test). Returns the
    output folder. Output masks carry the input geometry (nnU-Net guarantees this).
    `num_processes` sizes the preprocessing/export worker pools — raise it for
    folders of many small files (e.g. exploded CINE phases) where per-file I/O,
    not GPU compute, dominates.
    """
    setup_env(cfg)                               # nnU-Net env + nnUNet_extTrainer
    predictor = make_predictor(device=device, tta=tta)
    mfolder = model_folder(cfg, dataset, trainer, configuration)
    predictor.initialize_from_trained_model_folder(
        str(mfolder), use_folds=tuple(folds), checkpoint_name=checkpoint)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    npx = max(1, int(num_processes))
    predictor.predict_from_files(
        str(input_dir), str(output_dir),
        save_probabilities=save_probabilities, overwrite=True,
        num_processes_preprocessing=npx, num_processes_segmentation_export=npx)
    return output_dir
