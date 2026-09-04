# ============================================================================
# task1_cine/trainers.py
#
# Purpose:
#   Task-1 (Cine) nnU-Net trainer(s). nnUNetTrainerCMR = default nnU-Net + our
#   GIN and histogram-matching cross-vendor augmentations (from the shared base).
#   Discovered by nnU-Net via the nnUNet_extTrainer env var (set by train.py).
#
# Usage:    nnUNetv2_train <ID> <config> <fold> -tr nnUNetTrainerCMR
# ============================================================================
from __future__ import annotations

import sys
from pathlib import Path

# Make `common` and `augmentation` importable when nnU-Net imports this module
# from an external trainer path (no hard-coded paths — derived from __file__).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.nnunet_trainers import nnUNetTrainerCMRBase, SmokeMixin   # noqa: E402


class nnUNetTrainerCMR(nnUNetTrainerCMRBase):
    """Cine trainer: nnU-Net defaults + GIN + histogram-matching augmentation."""
    pass


class nnUNetTrainerCMR_smoke(SmokeMixin, nnUNetTrainerCMR):
    """Tiny-budget variant (1 epoch, 2 iters) for the wiring smoke test."""
    pass
