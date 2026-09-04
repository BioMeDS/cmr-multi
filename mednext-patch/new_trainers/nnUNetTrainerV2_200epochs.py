#    Copyright 2020 Division of Medical Image Computing, German Cancer Research
#    Center (DKFZ), Heidelberg, Germany. Licensed under the Apache License,
#    Version 2.0. See http://www.apache.org/licenses/LICENSE-2.0
#
# Standard nnU-Net v1 trainer capped at 200 epochs, used for the 2D LAX
# specialists (CMR-MULTI). MedNeXt has no 2D trainer, so the long-axis views are
# trained with the plain nnU-Net 2D UNet; this subclass only shortens the
# schedule from the default 1000 epochs so the polynomial LR anneals over 200
# (matching the 3D SAX specialists). Everything else is unchanged.
from nnunet_mednext.training.network_training.nnUNetTrainerV2 import nnUNetTrainerV2


class nnUNetTrainerV2_200epochs(nnUNetTrainerV2):
    def __init__(self, plans_file, fold, output_folder=None, dataset_directory=None,
                 batch_dice=True, stage=None, unpack_data=True, deterministic=True, fp16=False):
        super().__init__(plans_file, fold, output_folder, dataset_directory, batch_dice,
                         stage, unpack_data, deterministic, fp16)
        self.max_num_epochs = 200
