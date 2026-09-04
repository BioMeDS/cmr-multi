# ============================================================================
# common/nnunet_trainers.py
#
# Purpose:
#   Shared nnU-Net trainer machinery for CMR-MULTI. Provides a base trainer that
#   injects our cross-vendor domain augmentations (GIN + histogram matching)
#   into nnU-Net's default training transforms, plus a scar-focused mixin
#   (compound Dice+TopK loss and stronger foreground oversampling) used by the
#   LGE scar stage.
#
#   nnU-Net stays the engine: we only override get_training_transforms / _build_loss.
#
# Inputs:   config.yaml (augmentation params) + the standard nnU-Net trainer args.
# Outputs:  trainer classes discovered via nnUNet_extTrainer (set by train.py).
# Pipeline: subclassed by task1_cine/trainers.py and task2_lge/trainers.py.
# ============================================================================
from __future__ import annotations

from typing import List, Optional

import torch

from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTansform
from batchgeneratorsv2.transforms.nnunet.seg_to_onehot import MoveSegAsOneHotToDataTransform
from batchgeneratorsv2.transforms.utils.seg_to_regions import ConvertSegmentationToRegionsTransform

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss

from augmentation.gin import GINTransform
from augmentation.histogram_matching import HistogramMatchingTransform, load_reference_bank

# Transforms that must remain at the TAIL of the pipeline; our intensity augs go
# before the first of these.
_TAIL_TYPES = (RemoveLabelTansform, MoveSegAsOneHotToDataTransform,
               ConvertSegmentationToRegionsTransform, DownsampleSegForDSTransform)


class nnUNetTrainerCMRBase(nnUNetTrainer):
    """nnU-Net trainer that adds GIN + histogram-matching domain augmentation."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # Apply our configured training length here (before configure_optimizers
        # builds the PolyLR scheduler from self.num_epochs). null -> keep nnU-Net
        # default. The smoke trainers re-cap this to 1 in on_train_start.
        cfg = self._cmr_config()
        if cfg is not None:
            ep = cfg.get("training", "num_epochs", default=None)
            if ep is not None:
                self.num_epochs = int(ep)

    # ---- config plumbing ----------------------------------------------------
    def _cmr_config(self):
        from common.config import load_config
        try:
            return load_config()
        except Exception:  # noqa: BLE001 — never break training on config issues
            return None

    def _histogram_references(self, cfg) -> Optional[List]:
        """Load this dataset's histogram bank if present (else None -> no-op)."""
        if cfg is None:
            return None
        bank_dir = cfg.get("augmentation", "histogram_matching", "bank_dir",
                           default=None)
        if not bank_dir:
            return None
        try:
            name = self.plans_manager.dataset_name
        except Exception:  # noqa: BLE001
            return None
        path = cfg._resolve(bank_dir) / f"{name}.npz"
        return load_reference_bank(path) if path.exists() else None

    def _build_cmr_augmentations(self) -> List[BasicTransform]:
        cfg = self._cmr_config()
        aug = (cfg.get("augmentation", default={}) if cfg else {}) or {}
        extra: List[BasicTransform] = []

        gin = aug.get("gin", {})
        if gin.get("enabled", True):
            extra.append(RandomTransform(
                GINTransform(
                    n_layers=gin.get("n_layers", 4),
                    n_channels=gin.get("n_channels", 2),
                    blend_range=tuple(gin.get("blend_alpha_range", (0.3, 1.0))),
                ),
                apply_probability=float(gin.get("p", 0.5)),
            ))

        hm = aug.get("histogram_matching", {})
        if hm.get("enabled", True):
            refs = self._histogram_references(cfg)
            if refs:
                extra.append(RandomTransform(
                    HistogramMatchingTransform(references=refs),
                    apply_probability=float(hm.get("p", 0.3)),
                ))
        return extra

    # ---- transform override -------------------------------------------------
    def get_training_transforms(self, patch_size, rotation_for_DA, deep_supervision_scales,
                                mirror_axes, do_dummy_2d_data_aug, use_mask_for_norm=None,
                                is_cascaded=False, foreground_labels=None, regions=None,
                                ignore_label=None) -> BasicTransform:
        compose = nnUNetTrainer.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes,
            do_dummy_2d_data_aug, use_mask_for_norm, is_cascaded, foreground_labels,
            regions, ignore_label)
        transforms = compose.transforms

        # Insert our augs right before the first tail (seg-restructuring/DS) transform.
        insert_at = next((i for i, t in enumerate(transforms)
                          if isinstance(t, _TAIL_TYPES)), len(transforms))
        for t in reversed(self._build_cmr_augmentations()):
            transforms.insert(insert_at, t)
        return ComposeTransforms(transforms)


class SmokeMixin:
    """Tiny-budget overrides so a fold trains in seconds (wiring proof only).

    Set in on_train_start (after nnUNetTrainer.__init__ has assigned the
    defaults) so we don't disturb nnU-Net's init-kwargs capture / checkpointing.
    """

    def on_train_start(self):
        super().on_train_start()
        self.num_epochs = 1
        self.num_iterations_per_epoch = 2
        self.num_val_iterations_per_epoch = 1


class TverskyLoss(MemoryEfficientSoftDiceLoss):
    """Tversky loss (Salehi et al., 2017): Dice generalised with separate weights
    on false negatives (`alpha`) and false positives (`beta`). alpha>beta penalises
    MISSES more — the right bias for a small, easily-under-segmented class like
    scar (the model tends to predict empty scar). alpha=beta=0.5 recovers Dice.
    Mirrors MemoryEfficientSoftDiceLoss's tensor handling exactly, only swapping
    the final Dice ratio for the Tversky ratio."""

    def __init__(self, *args, alpha: float = 0.7, beta: float = 0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha, self.beta = float(alpha), float(beta)

    def forward(self, x, y, loss_mask=None):
        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)
        axes = tuple(range(2, x.ndim))
        with torch.no_grad():
            if x.ndim != y.ndim:
                y = y.view((y.shape[0], 1, *y.shape[1:]))
            if x.shape == y.shape:
                y_onehot = y.to(torch.float32)
            else:
                y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.float32)
                y_onehot.scatter_(1, y.long(), 1)
            if not self.do_bg:
                y_onehot = y_onehot[:, 1:]
            sum_gt = (y_onehot.sum(axes, dtype=torch.float32) if loss_mask is None
                      else (y_onehot * loss_mask).sum(axes, dtype=torch.float32))
        if not self.do_bg:
            x = x[:, 1:]
        if loss_mask is None:
            intersect = (x * y_onehot).sum(axes, dtype=torch.float32)
            sum_pred = x.sum(axes, dtype=torch.float32)
        else:
            intersect = (x * y_onehot * loss_mask).sum(axes, dtype=torch.float32)
            sum_pred = (x * loss_mask).sum(axes, dtype=torch.float32)
        if self.batch_dice:
            if self.ddp:
                from nnunetv2.utilities.ddp_allgather import AllGatherGrad
                intersect = AllGatherGrad.apply(intersect).sum(0)
                sum_pred = AllGatherGrad.apply(sum_pred).sum(0)
                sum_gt = AllGatherGrad.apply(sum_gt).sum(0)
            intersect = intersect.sum(0, dtype=torch.float32)
            sum_pred = sum_pred.sum(0, dtype=torch.float32)
            sum_gt = sum_gt.sum(0, dtype=torch.float32)
        fn = sum_gt - intersect              # false negatives (missed scar)
        fp = sum_pred - intersect            # false positives
        tversky = (intersect + self.smooth) / (
            intersect + self.alpha * fn + self.beta * fp + self.smooth).clamp_min(1e-8)
        return -tversky.mean()


class ScarFocusMixin:
    """
    Scar-focused training tweaks for the LGE scar stage:
      * compound loss = FN-weighted Tversky + TopK-CE (Tversky lifts recall on the
        small, easily-missed SCAR class; TopK mines the hardest pixels),
      * stronger foreground oversampling so scar-bearing patches appear often.
    All knobs are config-driven under `scar_train:` so retrains are tunable.
    """

    oversample_foreground_percent = 0.5      # default 0.33; scar is rare

    def _scar_train_cfg(self) -> dict:
        cfg = self._cmr_config()
        return (cfg.get("scar_train", default={}) if cfg else {}) or {}

    def on_train_start(self):
        # Set oversampling BEFORE super() builds the dataloaders.
        self.oversample_foreground_percent = float(
            self._scar_train_cfg().get("oversample_foreground_percent",
                                       self.oversample_foreground_percent))
        super().on_train_start()

    def _build_loss(self):
        from nnunetv2.training.loss.compound_losses import DC_and_topk_loss
        from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
        from nnunetv2.utilities.helpers import softmax_helper_dim1
        import numpy as np
        sc = self._scar_train_cfg()

        loss = DC_and_topk_loss(
            {"batch_dice": self.configuration_manager.batch_dice,
             "smooth": 1e-5, "do_bg": False, "ddp": self.is_ddp},
            {"k": int(sc.get("topk_k", 10)), "label_smoothing": 0.0},
            weight_ce=float(sc.get("weight_ce", 1.0)),
            weight_dice=float(sc.get("weight_dice", 1.0)),
            ignore_label=self.label_manager.ignore_label,
        )
        # Swap the Dice term for FN-weighted Tversky (default) to lift scar recall.
        if str(sc.get("loss", "tversky")).lower() == "tversky":
            loss.dc = TverskyLoss(
                apply_nonlin=softmax_helper_dim1,
                batch_dice=self.configuration_manager.batch_dice,
                do_bg=False, smooth=1e-5, ddp=self.is_ddp,
                alpha=float(sc.get("tversky_alpha", 0.7)),
                beta=float(sc.get("tversky_beta", 0.3)))
        if self._do_i_compile():
            loss.dc = torch.compile(loss.dc)
        if self.enable_deep_supervision:
            scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(scales))])
            weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)
        return loss
