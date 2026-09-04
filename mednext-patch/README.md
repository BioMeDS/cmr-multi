# MedNeXt fork: local changes

This pipeline runs on [MedNeXt](https://github.com/MIC-DKFZ/MedNeXt) (a fork of
nnU-Net **v1**, package `nnunet_mednext`, CLI `mednextv1_*`). Rather than vendor a
copy of that repository, the changes needed to reproduce our results are shipped
here as a patch plus three new files.

Upstream commit these were developed against:

    0b78ed869fbd1cc2fd38754d2f8519f1b72d43ba   (2024-11-02)

## Applying

```bash
git clone https://github.com/MIC-DKFZ/MedNeXt.git mednext
cd mednext
git checkout 0b78ed869fbd1cc2fd38754d2f8519f1b72d43ba

git apply /path/to/mednext-patch/upstream-compat.patch

cp /path/to/mednext-patch/new_trainers/nnUNetTrainerV2_MedNeXt2D.py \
   nnunet_mednext/training/network_training/MedNeXt/
cp /path/to/mednext-patch/new_trainers/nnUNetTrainerV2_200epochs.py \
   /path/to/mednext-patch/new_trainers/nnUNetTrainerV2_200epochs_AdamW.py \
   nnunet_mednext/training/network_training/

pip install -e .
```

## What the patch changes (3 files, 4 lines)

| file | change | why |
|---|---|---|
| `training/model_restore.py` | `torch.load(..., weights_only=False)` | PyTorch 2.6 flipped the `weights_only` default to `True`, which refuses to unpickle nnU-Net's checkpoint objects |
| `training/network_training/network_trainer.py` | same | same |
| `training/network_training/nnUNetTrainerV2.py` | `max_num_epochs` reads `MEDNEXT_MAX_EPOCHS` | epoch count becomes configuration rather than a source edit |

## What the new trainers add

| file | purpose |
|---|---|
| `nnUNetTrainerV2_MedNeXt2D.py` | **2D MedNeXt trainers.** The MedNeXt *architecture* already supports 2D via its `dim` argument, but upstream ships 3D trainers only. This exposes 2D by setting `conv_op=nn.Conv2d`, a softmax inference nonlinearity, rank-2 pooling kernels (`[[2, 2]] * 6`), and `input_shape_must_be_divisible_by = 2**5`. Required for the five long-axis views, which have 3–7 slices. |
| `nnUNetTrainerV2_200epochs.py` | Standard nnU-Net 2D at a 200-epoch budget — the long-axis backbone used in the mixed configuration. |
| `nnUNetTrainerV2_200epochs_AdamW.py` | nnU-Net architecture with MedNeXt's optimiser (AdamW, 1e-3). The control arm that separates architecture from optimisation; without it a MedNeXt-vs-nnU-Net comparison confounds the two. |

Which trainer runs for which view is selected in `configs/default.yaml` under
`mednext.arms` — see the `--arm` flag on the training and inference entry points.

## Licence

MedNeXt is distributed by MIC-DKFZ under Apache 2.0. The patch and the three new
files are modifications to that work and carry the same licence; the upstream
`LICENSE` and `NOTICE` obligations apply to any redistribution.
