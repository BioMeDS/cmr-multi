#    Copyright 2020 Division of Medical Image Computing, German Cancer Research
#    Center (DKFZ), Heidelberg, Germany. Licensed under the Apache License,
#    Version 2.0. See http://www.apache.org/licenses/LICENSE-2.0
#
# 2D MedNeXt trainers, added for the CMR-MULTI long-axis specialists.
#
# The MedNeXt architecture itself already supports 2D: MedNextV1 takes a `dim`
# argument and blocks.py plumbs it down to nn.Conv2d throughout. What this fork
# lacks is trainers that use it. Every initialize_network in
# nnUNetTrainerV2_MedNeXt.py constructs the network without passing `dim`, so it
# defaults to '3d', and the nnU-Net wrapper hard-codes conv_op = nn.Conv3d. Three
# things therefore have to change for a 2D run:
#
#   1. the wrapper must report conv_op = nn.Conv2d, otherwise nnU-Net selects the
#      3D sliding-window inference and augmentation code paths;
#   2. initialize_network must pass dim='2d';
#   3. process_plans must emit 2-element pooling kernels. The MedNeXt base
#      trainer overwrites them with [2, 2, 2] so that every deep supervision head
#      is used, and setup_DA_params derives deep_supervision_scales from them --
#      left at 3 elements the downsampled segmentation targets come out with the
#      wrong rank and training fails in the loss.
#
# Optimiser, LR schedule and deep supervision head count are inherited unchanged
# from the 3D trainers, so a 2D run differs from its 3D counterpart only in
# convolution dimensionality. Epoch count honours MEDNEXT_MAX_EPOCHS as usual.
#
# NOTE for the backbone comparison. Inheriting nnUNetTrainerV2_Optim_and_LR also
# inherits MedNeXt's optimiser recipe, AdamW at lr 1e-3, where plain nnU-Net uses
# SGD at lr 1e-2. That keeps these long-axis models consistent with the 3D SAX
# MedNeXt models, which used the same recipe, but it means a run against
# nnUNetTrainerV2_200epochs differs in architecture AND optimisation. Train
# nnUNetTrainerV2_200epochs_AdamW as a third arm to separate the two effects, and
# do not report this as a pure architecture comparison without it. Every other
# setting is identical across the three trainers; scripts/audit_controlled.py
# resolves and diffs them to prove it.

import torch
import torch.nn as nn

from nnunet_mednext.network_architecture.mednextv1.MedNextV1 import MedNeXt as MedNeXt_Orig
from nnunet_mednext.network_architecture.neural_network import SegmentationNetwork
from nnunet_mednext.training.network_training.MedNeXt.nnUNetTrainerV2_MedNeXt import \
    nnUNetTrainerV2_Optim_and_LR
from nnunet_mednext.utilities.nd_softmax import softmax_helper


class MedNeXt2D(MedNeXt_Orig, SegmentationNetwork):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Segmentation Network Params. Needed for the nnUNet evaluation pipeline
        self.conv_op = nn.Conv2d
        self.inference_apply_nonlin = softmax_helper
        self.input_shape_must_be_divisible_by = 2 ** 5
        self.num_classes = kwargs['n_classes']


class nnUNetTrainerV2_MedNeXt2D(nnUNetTrainerV2_Optim_and_LR):
    """Base for the 2D MedNeXt variants. Subclasses only set mednext_kwargs."""

    mednext_kwargs = None

    def process_plans(self, plans):
        super().process_plans(plans)
        if self.threeD:
            raise RuntimeError(
                "%s is a 2D trainer but the plans describe a 3D configuration "
                "(patch size %s). Train with the '2d' configuration, or use the "
                "3D MedNeXt trainers in nnUNetTrainerV2_MedNeXt.py."
                % (self.__class__.__name__, str(self.patch_size))
            )
        # Same intent as the 3D base trainer -- force all deep supervision
        # outputs to be used -- but with 2-element kernels so that
        # deep_supervision_scales matches the rank of 2D batches.
        num_of_outputs_in_mednext = 5
        self.net_num_pool_op_kernel_sizes = [[2, 2] for _ in range(num_of_outputs_in_mednext + 1)]

    def initialize_network(self):
        assert self.mednext_kwargs is not None, \
            "%s must define mednext_kwargs" % self.__class__.__name__
        self.network = MedNeXt2D(
            in_channels=self.num_input_channels,
            n_classes=self.num_classes,
            dim='2d',
            **self.mednext_kwargs
        )

        if torch.cuda.is_available():
            self.network.cuda()


# Kernels of size 3 ---------------------------------------------------------

class nnUNetTrainerV2_MedNeXt2D_S_kernel3(nnUNetTrainerV2_MedNeXt2D):
    mednext_kwargs = dict(
        n_channels=32,
        exp_r=2,
        kernel_size=3,
        deep_supervision=True,
        do_res=True,
        do_res_up_down=True,
        block_counts=[2, 2, 2, 2, 2, 2, 2, 2, 2],
    )


class nnUNetTrainerV2_MedNeXt2D_B_kernel3(nnUNetTrainerV2_MedNeXt2D):
    mednext_kwargs = dict(
        n_channels=32,
        exp_r=[2, 3, 4, 4, 4, 4, 4, 3, 2],
        kernel_size=3,
        deep_supervision=True,
        do_res=True,
        do_res_up_down=True,
        block_counts=[2, 2, 2, 2, 2, 2, 2, 2, 2],
    )


class nnUNetTrainerV2_MedNeXt2D_M_kernel3(nnUNetTrainerV2_MedNeXt2D):
    mednext_kwargs = dict(
        n_channels=32,
        exp_r=[2, 3, 4, 4, 4, 4, 4, 3, 2],
        kernel_size=3,
        deep_supervision=True,
        do_res=True,
        do_res_up_down=True,
        block_counts=[3, 4, 4, 4, 4, 4, 4, 4, 3],
        checkpoint_style='outside_block',
    )


class nnUNetTrainerV2_MedNeXt2D_L_kernel3(nnUNetTrainerV2_MedNeXt2D):
    mednext_kwargs = dict(
        n_channels=32,
        exp_r=[3, 4, 8, 8, 8, 8, 8, 4, 3],
        kernel_size=3,
        deep_supervision=True,
        do_res=True,
        do_res_up_down=True,
        block_counts=[3, 4, 8, 8, 8, 8, 8, 4, 3],
        checkpoint_style='outside_block',
    )


# Kernels of size 5 ---------------------------------------------------------

class nnUNetTrainerV2_MedNeXt2D_S_kernel5(nnUNetTrainerV2_MedNeXt2D_S_kernel3):
    mednext_kwargs = dict(nnUNetTrainerV2_MedNeXt2D_S_kernel3.mednext_kwargs, kernel_size=5)


class nnUNetTrainerV2_MedNeXt2D_B_kernel5(nnUNetTrainerV2_MedNeXt2D_B_kernel3):
    mednext_kwargs = dict(nnUNetTrainerV2_MedNeXt2D_B_kernel3.mednext_kwargs, kernel_size=5)


class nnUNetTrainerV2_MedNeXt2D_M_kernel5(nnUNetTrainerV2_MedNeXt2D_M_kernel3):
    mednext_kwargs = dict(nnUNetTrainerV2_MedNeXt2D_M_kernel3.mednext_kwargs, kernel_size=5)


class nnUNetTrainerV2_MedNeXt2D_L_kernel5(nnUNetTrainerV2_MedNeXt2D_L_kernel3):
    mednext_kwargs = dict(nnUNetTrainerV2_MedNeXt2D_L_kernel3.mednext_kwargs, kernel_size=5)
