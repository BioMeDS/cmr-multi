"""Wrap MedNeXt (nnU-Net v1) training for a single sub-problem.

MedNeXt ships as a fork of nnU-Net v1 (package ``nnunet_mednext``, CLI
``mednextv1_*``). This trainer drives that CLI as a black box:

1. Sets the v1 env vars (``nnUNet_raw_data_base`` / ``nnUNet_preprocessed`` /
   ``RESULTS_FOLDER``).
2. Runs ``mednextv1_plan_and_preprocess`` with the custom 1mm planner.
3. Trains per fold. For kernel-5 with **UpKern**, it first trains the kernel-3
   model, then trains kernel-5 initialised from it
   (``-pretrained_weights <k3_ckpt> -resample_weights``).

Trainer class names follow MedNeXt's convention
``nnUNetTrainerV2_MedNeXt_{S,B,M,L}_kernel{3,5}``.
"""
from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

from src.config import Config
from src.data.registry import SubProblem
from src.training.loss_tracker import LossTracker

logger = logging.getLogger(__name__)


def mednext_available() -> bool:
    """Return True if the MedNeXt nnU-Net v1 package is importable."""
    import importlib.util

    return importlib.util.find_spec("nnunet_mednext") is not None


class SubProblemTrainer:
    """Run MedNeXt (nnU-Net v1) preprocessing + training for one sub-problem."""

    def __init__(self, cfg: Config, sp: SubProblem,
                 trainer_name: str | None = None) -> None:
        """
        Args:
            cfg: Loaded pipeline configuration.
            sp: The sub-problem this trainer drives.
            trainer_name: Explicit nnU-Net trainer class. Takes precedence over
                the name derived from ``model_size``/``kernel``. Required for
                trainers whose names do not follow MedNeXt's 3D convention --
                the 2D MedNeXt trainers and the nnU-Net control arms -- so the
                choice lives in the config rather than in string interpolation.
        """
        self.cfg = cfg
        self.sp = sp
        self.trainer_name = trainer_name
        m = cfg.mednext
        # Use model_size_2d for 2D (LAX) tasks if specified; fall back to model_size.
        if sp.configuration == "2d":
            self.size = str(m.get("model_size_2d", m.get("model_size", "M")))
        else:
            self.size = str(m.get("model_size", "M"))
        self.kernel = int(m.get("kernel", 3))
        self.use_upkern = bool(m.get("use_upkern", False)) and self.kernel == 5
        self.configuration = sp.configuration  # "2d" for LAX, "3d_fullres" for SAX
        self.plans = str(m.get("plans_identifier", "nnUNetPlansv2.1_trgSp_1x1x1"))
        self.planner_3d = str(m.get("planner_3d", "ExperimentPlanner3D_v21_customTargetSpacing_1x1x1"))
        self.planner_2d = str(m.get("planner_2d", "ExperimentPlanner2D_v21_customTargetSpacing_1x1x1"))
        self.checkpoint_name = str(m.get("checkpoint_name", "model_final_checkpoint"))
        self.fallback_trainer = str(m.get("fallback_trainer", "nnUNetTrainerV2"))

    # --- trainer class names ------------------------------------------------
    def kernel_trainer(self, kernel: int) -> str:
        """MedNeXt trainer class for a given kernel size (or the fallback)."""
        if not mednext_available():
            logger.warning("[%s] MedNeXt not importable; using fallback trainer '%s'.",
                           self.sp.name, self.fallback_trainer)
            return self.fallback_trainer
        return f"nnUNetTrainerV2_MedNeXt_{self.size}_kernel{kernel}"

    @property
    def final_trainer(self) -> str:
        """Trainer used for inference/packaging.

        An explicit ``trainer_name`` wins; otherwise the name is derived from
        the configured model size and kernel.
        """
        if self.trainer_name is not None:
            return self.trainer_name
        return self.kernel_trainer(self.kernel)

    # --- environment --------------------------------------------------------
    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["nnUNet_raw_data_base"] = str(self.cfg.paths.nnunet_raw_data_base)
        env["nnUNet_preprocessed"] = str(self.cfg.paths.nnunet_preprocessed)
        env["RESULTS_FOLDER"] = str(self.cfg.paths.results_folder)
        m = self.cfg.mednext
        is_2d = self.configuration == "2d"
        max_epochs = int(m.get("max_epochs_2d", 200) if is_2d else m.get("max_epochs_3d", 80))
        env["MEDNEXT_MAX_EPOCHS"] = str(max_epochs)
        return env

    def checkpoint_path(self, trainer: str, fold: int) -> Path:
        """Path to a trained model checkpoint (``.model``) in the v1 results tree."""
        return (
            self.cfg.paths.results_folder / "nnUNet" / self.configuration
            / self.sp.task_name / f"{trainer}__{self.plans}"
            / f"fold_{fold}" / f"{self.checkpoint_name}.model"
        )

    # --- subprocess helper --------------------------------------------------
    def _run(self, cmd: list[str], tracker: LossTracker | None = None) -> int:
        """Run a command, streaming output (and into a tracker when given)."""
        logger.info("[%s] $ %s", self.sp.name, " ".join(cmd))
        log_file = self.cfg.paths.logs_dir / f"{self.sp.name}_train.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            cmd, env=self._env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout is not None
        with log_file.open("a", encoding="utf-8") as fh:
            for line in proc.stdout:
                fh.write(line)
                if tracker is not None:
                    tracker.feed_line(line)
        proc.wait()
        if proc.returncode != 0:
            logger.error("[%s] command failed (exit %d): %s",
                         self.sp.name, proc.returncode, " ".join(cmd))
        return proc.returncode

    # --- pipeline steps -----------------------------------------------------
    def preprocess(self) -> int:
        """Run MedNeXt plan & preprocess with the custom 1mm planner."""
        cmd = [
            "mednextv1_plan_and_preprocess", "-t", str(self.sp.dataset_id),
            "-pl3d", self.planner_3d, "-pl2d", self.planner_2d,
        ]
        return self._run(cmd)

    def _train_cmd(self, trainer: str, fold: int,
                   pretrained: Path | None = None) -> list[str]:
        cmd = [
            "mednextv1_train", self.configuration, trainer,
            self.sp.task_name, str(fold), "-p", self.plans,
        ]
        if pretrained is not None:
            cmd += ["-pretrained_weights", str(pretrained), "-resample_weights"]
        return cmd

    def train_fold(self, fold: int) -> tuple[int, LossTracker]:
        """Train a single fold (UpKern two-stage when kernel-5)."""
        if self.use_upkern:
            return self._train_fold_upkern(fold)
        tracker = LossTracker(self.sp.name, fold, self.cfg.paths.logs_dir)
        rc = self._run(self._train_cmd(self.kernel_trainer(self.kernel), fold), tracker)
        self._finalise(tracker, fold)
        return rc, tracker

    def _train_fold_upkern(self, fold: int) -> tuple[int, LossTracker]:
        """Train kernel-3 first, then kernel-5 initialised from it."""
        k3_trainer = self.kernel_trainer(3)
        k5_trainer = self.kernel_trainer(5)

        # Stage 1: kernel-3 (skip if its checkpoint already exists).
        k3_ckpt = self.checkpoint_path(k3_trainer, fold)
        if k3_ckpt.exists():
            logger.info("[%s f%d] kernel-3 checkpoint present; skipping stage 1.",
                        self.sp.name, fold)
        else:
            logger.info("[%s f%d] UpKern stage 1/2: training kernel-3.", self.sp.name, fold)
            t3 = LossTracker(f"{self.sp.name}_k3", fold, self.cfg.paths.logs_dir)
            rc3 = self._run(self._train_cmd(k3_trainer, fold), t3)
            t3.save_csv(); t3.plot()
            if rc3 != 0 or not k3_ckpt.exists():
                logger.error("[%s f%d] kernel-3 stage failed; aborting UpKern.",
                             self.sp.name, fold)
                return rc3, t3

        # Stage 2: kernel-5 via UpKern.
        logger.info("[%s f%d] UpKern stage 2/2: training kernel-5 from %s.",
                    self.sp.name, fold, k3_ckpt.name)
        tracker = LossTracker(self.sp.name, fold, self.cfg.paths.logs_dir)
        rc = self._run(self._train_cmd(k5_trainer, fold, pretrained=k3_ckpt), tracker)
        self._finalise(tracker, fold)
        return rc, tracker

    def _finalise(self, tracker: LossTracker, fold: int) -> None:
        tracker.save_csv()
        tracker.plot()
        if tracker.detect_overfitting():
            logger.warning("[%s f%d] possible overfitting detected.", self.sp.name, fold)
        best = tracker.best_val_dice()
        logger.info("[%s f%d] best val dice: %s", self.sp.name, fold,
                    f"{best:.4f}" if best is not None else "n/a")

    def train_all_folds(self, folds: list[int]) -> dict[int, float | None]:
        """Preprocess once, then train each fold; returns best dice per fold."""
        self.preprocess()
        results: dict[int, float | None] = {}
        for fold in folds:
            _, tracker = self.train_fold(fold)
            results[fold] = tracker.best_val_dice()
        return results
