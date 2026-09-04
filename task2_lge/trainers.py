# ============================================================================
# task2_lge/trainers.py
#
# Purpose:
#   Task-2 (LGE) nnU-Net trainers:
#     * nnUNetTrainerCMRLGE  — default nnU-Net + GIN + histogram matching
#       (for the stage-1 multi-structure LGE models).
#     * nnUNetTrainerCMRScar — adds the scar-focused compound Dice+TopK loss and
#       stronger foreground oversampling (for the stage-2 scar cascade).
#   Discovered by nnU-Net via the nnUNet_extTrainer env var (set by train.py).
#
# Usage:    nnUNetv2_train <ID> <config> <fold> -tr nnUNetTrainerCMRScar
# ============================================================================
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.nnunet_trainers import (nnUNetTrainerCMRBase, ScarFocusMixin,   # noqa: E402
                                    SmokeMixin)


class nnUNetTrainerCMRLGE(nnUNetTrainerCMRBase):
    """Stage-1 LGE trainer: nnU-Net defaults + GIN + histogram matching."""
    pass


class nnUNetTrainerCMRScar(ScarFocusMixin, nnUNetTrainerCMRBase):
    """Stage-2 scar trainer: compound Tversky+TopK loss + scar oversampling."""
    pass


class nnUNetTrainerCMRScarTv8(nnUNetTrainerCMRScar):
    """Scar A/B variant: more aggressive Tversky FN weighting (alpha=0.8, beta=0.2)
    to push scar recall harder than the default 0.7/0.3. Trains to its OWN results
    folder, so it runs in parallel with nnUNetTrainerCMRScar with no config change.
    Evaluate with: eval_scar_cascade.py --scar-trainer nnUNetTrainerCMRScarTv8."""
    def _scar_train_cfg(self) -> dict:
        c = dict(super()._scar_train_cfg())
        c["tversky_alpha"], c["tversky_beta"] = 0.8, 0.2
        return c


class nnUNetTrainerCMRLGE_smoke(SmokeMixin, nnUNetTrainerCMRLGE):
    """Tiny-budget LGE variant for the wiring smoke test."""
    pass


class nnUNetTrainerCMRScar_smoke(SmokeMixin, nnUNetTrainerCMRScar):
    """Tiny-budget scar variant for the wiring smoke test."""
    pass
