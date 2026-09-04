"""Drive nnU-Net v1 / MedNeXt training for the per-view specialists.

Replaces the per-machine shell scripts that previously hardcoded absolute paths
and trainer names. Everything here is derived from two sources:

* :mod:`src.data.registry` — which sub-problems exist and whether each is 2D or
  3D. The single source of truth for label maps and dataset ids.
* :class:`src.config.Config` — where the data lives and which trainer backs each
  configuration.

Several workers can share one job list: each ``(sub-problem, fold)`` is claimed
with an atomic ``mkdir`` lock, so a second process on another GPU picks up the
next free job instead of duplicating work.
"""
from __future__ import annotations

import logging
import os
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from src.config import Config
from src.data.registry import REGISTRY, SubProblem, get_subproblem

logger = logging.getLogger(__name__)

#: Written by nnU-Net when a fold finishes; used as the completion marker.
_TRAIN_CLI = "mednextv1_train"


class LockBusy(RuntimeError):
    """Raised internally when another worker already holds a job's lock."""


@dataclass(frozen=True)
class TrainingJob:
    """One ``(sub-problem, fold)`` unit of training work."""

    subproblem: SubProblem
    fold: int
    trainer: str
    configuration: str
    max_epochs: int

    def __str__(self) -> str:
        return f"{self.subproblem.name} fold{self.fold} [{self.trainer}]"


class SpecialistTrainer:
    """Plan and run training jobs for the per-view specialists.

    Args:
        config: Loaded pipeline configuration.
        arm: Which backbone arm to train. ``None`` uses ``mednext.trainers``;
            naming an arm selects the corresponding block under ``mednext.arms``
            so comparison arms write to separate result directories.
    """

    def __init__(self, config: Config, arm: str | None = None) -> None:
        self.config = config
        self.arm = arm
        self._trainers = self._resolve_trainers(config, arm)

    # --- configuration ---------------------------------------------------

    @staticmethod
    def _resolve_trainers(config: Config, arm: str | None) -> dict[str, str]:
        if arm is None:
            return dict(config.mednext.get("trainers", {}))
        arms = config.mednext.get("arms", {})
        if arm not in arms:
            raise KeyError(
                f"Unknown arm '{arm}'. Declared arms: {sorted(arms)}. "
                "Arms live under 'mednext.arms' in the config."
            )
        return dict(arms[arm])

    def trainer_for(self, subproblem: SubProblem) -> str | None:
        """Trainer class for a sub-problem, or ``None`` if this arm skips it.

        An arm may legitimately cover only part of the pipeline: the ``nnunet``
        and ``adamw`` control arms exist only for the 2D long-axis views, since
        the short-axis specialists are MedNeXt in every arm.
        """
        return self._trainers.get(subproblem.configuration)

    # --- filesystem layout -----------------------------------------------

    def model_dir(self, subproblem: SubProblem, trainer: str) -> Path:
        """nnU-Net v1 model directory for a sub-problem under a given trainer."""
        return (
            self.config.paths.results_folder
            / "nnUNet"
            / subproblem.configuration
            / subproblem.task_name
            / f"{trainer}__{self.config.plans_identifier}"
        )

    def checkpoint_path(self, subproblem: SubProblem, trainer: str, fold: int) -> Path:
        """Final-checkpoint path whose existence marks a fold as complete."""
        return (
            self.model_dir(subproblem, trainer)
            / f"fold_{fold}"
            / f"{self.config.checkpoint_name}.model"
        )

    def is_complete(self, subproblem: SubProblem, trainer: str, fold: int) -> bool:
        """Whether this fold already finished training."""
        return self.checkpoint_path(subproblem, trainer, fold).is_file()

    def has_preprocessed_data(self, subproblem: SubProblem) -> bool:
        """Whether nnU-Net preprocessing has produced data for this sub-problem."""
        return (self.config.paths.nnunet_preprocessed / subproblem.task_name).is_dir()

    # --- preflight -------------------------------------------------------

    def check_writable(self) -> None:
        """Fail early if the directories nnU-Net writes to are not writable.

        nnU-Net writes checkpoints under ``results_folder`` and unpacks ``.npy``
        arrays into ``nnunet_preprocessed``. When these live in another user's
        home the failure otherwise surfaces deep inside training, after minutes
        of setup.

        Raises:
            PermissionError: If either directory exists but cannot be written.
            FileNotFoundError: If either directory is missing.
        """
        for label in ("results_folder", "nnunet_preprocessed"):
            directory: Path = getattr(self.config.paths, label)
            if not directory.is_dir():
                raise FileNotFoundError(f"{label} does not exist: {directory}")
            probe = directory / f".write-probe.{os.getpid()}"
            try:
                probe.touch()
            except OSError as exc:
                raise PermissionError(
                    f"{label} is not writable by user "
                    f"'{os.environ.get('USER', os.getuid())}': {directory}"
                ) from exc
            finally:
                probe.unlink(missing_ok=True)

    # --- planning --------------------------------------------------------

    def plan(
        self,
        names: Sequence[str] | None = None,
        folds: Sequence[int] | None = None,
        *,
        reverse: bool = False,
    ) -> list[TrainingJob]:
        """Build the job list for this arm.

        Args:
            names: Sub-problem names to train. Defaults to every sub-problem the
                arm declares a trainer for.
            folds: Folds to train. Defaults to ``training.n_folds`` from config.
            reverse: Walk the list backwards. A second worker started with
                ``reverse=True`` meets the first in the middle, so two GPUs
                share the queue without coordination beyond the locks.

        Returns:
            Jobs in execution order. Sub-problems the arm does not cover are
            skipped silently; already-finished folds are retained so callers can
            report them.
        """
        selected = list(names) if names else list(REGISTRY)
        fold_list = list(folds) if folds is not None else list(range(self.config.n_folds))

        jobs: list[TrainingJob] = []
        for name in selected:
            subproblem = get_subproblem(name)
            trainer = self.trainer_for(subproblem)
            if trainer is None:
                logger.debug(
                    "arm %s declares no trainer for %s (%s); skipping",
                    self.arm, subproblem.name, subproblem.configuration,
                )
                continue
            for fold in fold_list:
                jobs.append(
                    TrainingJob(
                        subproblem=subproblem,
                        fold=fold,
                        trainer=trainer,
                        configuration=subproblem.configuration,
                        max_epochs=self.config.max_epochs_for(subproblem.configuration),
                    )
                )
        if reverse:
            jobs.reverse()
        return jobs

    # --- execution -------------------------------------------------------

    def _lock_root(self) -> Path:
        # Locks sit beside the results they guard, so they are writable wherever
        # the results are, and are namespaced per arm.
        return self.config.paths.results_folder / ".locks" / (self.arm or "default")

    @contextmanager
    def _claim(self, job: TrainingJob) -> Iterator[None]:
        """Claim a job with an atomic directory lock.

        Raises:
            LockBusy: If another worker holds the lock.
            PermissionError: If the lock cannot be created for any other reason,
                which would otherwise masquerade as contention.
        """
        root = self._lock_root()
        root.mkdir(parents=True, exist_ok=True)
        lock = root / f"{job.subproblem.name}_fold{job.fold}"
        try:
            lock.mkdir()
        except FileExistsError as exc:
            raise LockBusy(str(lock)) from exc
        except OSError as exc:
            raise PermissionError(f"cannot create lock {lock}: {exc}") from exc
        try:
            yield
        finally:
            try:
                lock.rmdir()
            except OSError:
                logger.warning("could not release lock %s", lock)

    def _environment(self, job: TrainingJob, gpu: int | None) -> dict[str, str]:
        """Environment for the training subprocess."""
        env = os.environ.copy()
        env["nnUNet_raw_data_base"] = str(self.config.paths.nnunet_raw_data_base)
        env["nnUNet_preprocessed"] = str(self.config.paths.nnunet_preprocessed)
        env["RESULTS_FOLDER"] = str(self.config.paths.results_folder)
        # The MedNeXt trainers read their epoch budget from the environment.
        env["MEDNEXT_MAX_EPOCHS"] = str(job.max_epochs)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        return env

    def command(self, job: TrainingJob) -> list[str]:
        """The ``mednextv1_train`` command line for a job."""
        return [
            _TRAIN_CLI,
            job.configuration,
            job.trainer,
            job.subproblem.task_name,
            str(job.fold),
            "-p",
            self.config.plans_identifier,
        ]

    def run(self, job: TrainingJob, *, gpu: int | None = None) -> bool:
        """Run one training job, streaming output to a per-job log file.

        Returns:
            True if training exited cleanly and produced the final checkpoint.
        """
        log_dir = self.config.paths.logs_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{job.subproblem.name}_{job.trainer}_fold{job.fold}.log"

        logger.info("training %s -> %s", job, log_path)
        with log_path.open("a", encoding="utf-8") as log_file:
            completed = subprocess.run(
                self.command(job),
                env=self._environment(job, gpu),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
            )
        ok = completed.returncode == 0 and self.is_complete(
            job.subproblem, job.trainer, job.fold
        )
        if not ok:
            logger.error(
                "training failed for %s (exit %d); see %s",
                job, completed.returncode, log_path,
            )
        return ok

    def run_all(
        self,
        jobs: Iterable[TrainingJob],
        *,
        gpu: int | None = None,
        skip_completed: bool = True,
    ) -> dict[str, int]:
        """Run a job list, skipping finished and locked jobs.

        Returns:
            Counts keyed ``trained`` / ``skipped`` / ``locked`` / ``failed``.
        """
        counts = {"trained": 0, "skipped": 0, "locked": 0, "failed": 0}
        for job in jobs:
            if skip_completed and self.is_complete(job.subproblem, job.trainer, job.fold):
                logger.info("skip %s (already complete)", job)
                counts["skipped"] += 1
                continue
            if not self.has_preprocessed_data(job.subproblem):
                logger.warning("skip %s (no preprocessed data)", job)
                counts["skipped"] += 1
                continue
            try:
                with self._claim(job):
                    # Re-check inside the lock: another worker may have finished
                    # this job between the check above and the claim.
                    if skip_completed and self.is_complete(
                        job.subproblem, job.trainer, job.fold
                    ):
                        logger.info("skip %s (completed while waiting)", job)
                        counts["skipped"] += 1
                        continue
                    counts["trained" if self.run(job, gpu=gpu) else "failed"] += 1
            except LockBusy:
                logger.info("skip %s (held by another worker)", job)
                counts["locked"] += 1
        return counts
