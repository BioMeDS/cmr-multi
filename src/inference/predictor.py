"""End-to-end inference: route -> predict (folds+TTA) -> post-process.

Prediction uses MedNeXt's nnU-Net **v1** CLI (``mednextv1_predict``): stage
inputs per sub-problem and predict with all folds. nnU-Net performs fold
ensembling and mirroring TTA internally; geometric TTA helpers
(:class:`TTAEnsembler`) remain available for offline experimentation.

Routing groups a mixed input folder into the correct specialist per file.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from src.config import Config
from src.data.registry import REGISTRY, SubProblem, get_subproblem
from src.data.router import try_route
from src.inference.ensemble import TTAEnsembler, softmax_to_segmentation
from src.postprocessing import pipeline as pp
from src.training.trainer import SubProblemTrainer
from src.utils.io import load_array, load_nifti, save_nifti

logger = logging.getLogger(__name__)


class Predictor:
    """Run the full inference pipeline for CMR-MULTI sub-problems."""

    def __init__(self, cfg: Config, arm: str | None = None,
                 folds: list[int] | None = None) -> None:
        """
        Args:
            cfg: Loaded pipeline configuration.
            arm: Backbone arm from ``mednext.arms``. Selects the trainer whose
                weights are loaded, so inference matches what was trained. When
                omitted the trainer is derived from ``model_size``/``kernel``.
            folds: Folds to ensemble. Defaults to ``inference.use_folds``.
        """
        self.cfg = cfg
        self.arm = arm
        self.folds = list(folds if folds is not None
                          else cfg.inference.get("use_folds", list(range(cfg.n_folds))))
        self.tta = TTAEnsembler(cfg.training.get("tta_transforms", []))
        self._env_trainers: dict[str, SubProblemTrainer] = {}

    # --- environment / arch lookup -----------------------------------------
    def _arm_trainer_name(self, sp: SubProblem) -> str | None:
        """Trainer class declared by the selected arm for this sub-problem."""
        if self.arm is None:
            return None
        arms = self.cfg.mednext.get("arms", {})
        if self.arm not in arms:
            raise KeyError(
                f"Unknown arm '{self.arm}'. Declared arms: {sorted(arms)}."
            )
        return arms[self.arm].get(sp.configuration)

    def _trainer(self, sp: SubProblem) -> SubProblemTrainer:
        if sp.name not in self._env_trainers:
            self._env_trainers[sp.name] = SubProblemTrainer(
                self.cfg, sp, trainer_name=self._arm_trainer_name(sp)
            )
        return self._env_trainers[sp.name]

    # --- routing ------------------------------------------------------------
    def group_by_subproblem(self, input_dir: Path) -> dict[str, list[Path]]:
        """Group input ``.nii.gz`` files by the sub-problem they route to."""
        groups: dict[str, list[Path]] = {}
        for f in sorted(Path(input_dir).glob("*.nii.gz")):
            sp = try_route(f)
            if sp is None:
                continue
            groups.setdefault(sp.name, []).append(f)
        return groups

    # --- subprocess backend -------------------------------------------------
    def _predict_subprocess(self, sp: SubProblem, staged_in: Path, raw_out: Path) -> int:
        trainer = self._trainer(sp)
        cmd = [
            "mednextv1_predict",
            "-i", str(staged_in),
            "-o", str(raw_out),
            "-t", str(sp.dataset_id),
            "-m", trainer.configuration,
            "-tr", trainer.final_trainer,
            "-p", trainer.plans,
            "-chk", trainer.checkpoint_name,
            "-f", *[str(f) for f in self.folds],
        ]
        if self.cfg.inference.get("save_probabilities", False):
            cmd.append("--save_npz")
        logger.info("[%s] $ %s", sp.name, " ".join(cmd))
        proc = subprocess.run(cmd, env=trainer._env(), text=True,
                              capture_output=True)
        if proc.returncode != 0:
            logger.error("[%s] predict failed: %s", sp.name, proc.stderr[-2000:])
        return proc.returncode

    @staticmethod
    def _stage_inputs(files: list[Path], staged_in: Path) -> None:
        """Copy inputs into nnU-Net naming (``{case}_0000.nii.gz``)."""
        staged_in.mkdir(parents=True, exist_ok=True)
        for f in files:
            stem = f.name[: -len(".nii.gz")]
            target = staged_in / (stem + "_0000.nii.gz")
            if not target.exists():
                shutil.copy2(f, target)

    # --- public API ---------------------------------------------------------
    def predict_subproblem(
        self, sp: SubProblem, files: list[Path], output_dir: Path,
        postprocess: bool = True,
    ) -> list[Path]:
        """Predict a batch of files belonging to one sub-problem."""
        output_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        with tempfile.TemporaryDirectory() as tmp:
            staged_in = Path(tmp) / "in"
            raw_out = Path(tmp) / "out"
            self._stage_inputs(files, staged_in)
            rc = self._predict_subprocess(sp, staged_in, raw_out)
            if rc != 0:
                return written
            for pred in sorted(raw_out.glob("*.nii.gz")):
                seg = load_array(pred, dtype=np.uint8)
                ref = load_nifti(pred)
                if postprocess:
                    # Post-processing cleans structural labels (LV/myo/RV) and
                    # preserves the model's raw scar untouched (see pipeline.apply_all).
                    # Signal-based scar refinement is disabled, so no image is needed.
                    seg = pp.apply_all(seg, sp, image=None, spacing=ref.header.get_zooms()[:3])
                out_path = output_dir / pred.name
                save_nifti(seg.astype(np.uint8), out_path, reference=ref)
                written.append(out_path)
        logger.info("[%s] wrote %d predictions -> %s", sp.name, len(written), output_dir)
        return written

    def predict_folder(
        self, input_dir: Path, output_dir: Path,
        subproblem: str | None = None, postprocess: bool = True,
    ) -> dict[str, list[Path]]:
        """Predict every file in ``input_dir`` (routing per-file unless pinned).

        Args:
            input_dir: Folder of ``.nii.gz`` images.
            output_dir: Destination for predicted masks.
            subproblem: If given, force all files to this specialist; else route.
            postprocess: Apply the post-processing pipeline.

        Returns:
            Mapping ``subproblem_name -> [written paths]``.
        """
        input_dir, output_dir = Path(input_dir), Path(output_dir)
        if subproblem and subproblem != "all":
            sp = get_subproblem(subproblem)
            files = sorted(input_dir.glob("*.nii.gz"))
            return {sp.name: self.predict_subproblem(sp, files, output_dir, postprocess)}

        results: dict[str, list[Path]] = {}
        for name, files in self.group_by_subproblem(input_dir).items():
            sp = REGISTRY[name]
            results[name] = self.predict_subproblem(sp, files, output_dir, postprocess)
        return results
