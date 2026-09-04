#    Copyright 2020 Division of Medical Image Computing, German Cancer Research
#    Center (DKFZ), Heidelberg, Germany. Licensed under the Apache License,
#    Version 2.0. See http://www.apache.org/licenses/LICENSE-2.0
#
# Control arm for the backbone comparison: the standard nnU-Net 2D architecture
# trained with MedNeXt's optimiser recipe.
#
# The MedNeXt trainers inherit nnUNetTrainerV2_Optim_and_LR, which swaps nnU-Net's
# SGD at lr 1e-2 for AdamW at lr 1e-3. That means a plain MedNeXt-vs-nnU-Net run
# differs in two things at once, architecture and optimisation, and a win cannot
# be attributed to either. Training this trainer alongside the other two gives
# three arms that separate them:
#
#   nnUNetTrainerV2_200epochs             nnU-Net UNet + SGD    (the submitted models)
#   nnUNetTrainerV2_200epochs_AdamW       nnU-Net UNet + AdamW  (this file)
#   nnUNetTrainerV2_MedNeXt2D_M_kernel3   MedNeXt      + AdamW
#
# Everything else -- plans, patch and batch size, augmentation, folds, 200-epoch
# schedule, weight decay, foreground oversampling -- is identical across all
# three, as verified by scripts/audit_controlled.py.
import torch

from nnunet_mednext.training.network_training.nnUNetTrainerV2_200epochs import \
    nnUNetTrainerV2_200epochs


class nnUNetTrainerV2_200epochs_AdamW(nnUNetTrainerV2_200epochs):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial_lr = 1e-3

    def initialize_optimizer_and_scheduler(self):
        assert self.network is not None, "self.initialize_network must be called first"
        self.optimizer = torch.optim.AdamW(self.network.parameters(),
                                           self.initial_lr,
                                           weight_decay=self.weight_decay,
                                           eps=1e-4  # 1e-8 might cause nans in fp16
                                           )
        self.lr_scheduler = None
