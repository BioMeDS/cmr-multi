# `task2_lge/` — LGE scar segmentation + quantitative analysis

Task 2: segment LV / MYO / SCAR / RV (+ atrial wall) on LGE, then quantify scar
mass / burden. Engine = nnU-Net v2 ResEnc, with a scar-focused cascade.

## Datasets
| nnU-Net dataset | dim | nnU-Net config | structures (net idx) |
|---|---|---|---|
| `Dataset021_LGE_SAX` | 3D | `3d_fullres` | 1:LV 2:MYO 3:SCAR 4:RV |
| `Dataset022_LGE_2CH` | thin 3D | `2d` | 1:LV 2:MYO 3:SCAR |
| `Dataset023_LGE_4CH` | thin 3D | `2d` | 1:LV 2:MYO 3:SCAR 4:RV |
| `Dataset024_LGE_RAS` | 3D | `3d_fullres` | 1:**LA** (LASC2018; "RAS" name is misleading) |

LGE volumes are well-formed 3D / thin stacks → plain pass-through with label
harmonization. **SCAR is absent in no-scar patients** — handled as valid.

## Modules
| File | Role |
|---|---|
| `convert_to_nnunet.py` | Build Dataset021–024 (wraps `common.nnunet_convert`). |
| `trainers.py` | `nnUNetTrainerCMRLGE` (GIN+HM); `nnUNetTrainerCMRScar` (Dice+TopK + scar oversampling). |
| `train.py` / `predict.py` | ResEnc plan/train; 5-fold + TTA inference (+`--postprocess`). |
| `postprocess.py` | Anatomical rules (LV-in-MYO, **SCAR confined to MYO**, RAS=LA). |
| `stage2_scar_cascade.py` | Build `Dataset025_LGE_SCAR_ROI` (MYO-ROI crops) + `predict_cascade` (ROI→focused scar model→paste back→merge). |
| `intensity_postproc.py` | n-SD / FWHM scar refinement within MYO; combine `dl/intensity/union/intersection/dl_gated_by_intensity`. |

> Coming next: `clinical_metrics.py` (scar mass/burden — GT scar mass = `Scar_Quality`).

## Scar cascade (stage 2)
```bash
python task2_lge/stage2_scar_cascade.py build           # Dataset025 MYO-ROI crops (binary scar)
python task2_lge/train.py plan  --datasets Dataset025_LGE_SCAR_ROI
python scripts/make_splits.py   --datasets Dataset025_LGE_SCAR_ROI
python task2_lge/train.py train --dataset  Dataset025_LGE_SCAR_ROI --fold 0 \
    --trainer nnUNetTrainerCMRScar --config 3d_fullres --device cuda
python task2_lge/stage2_scar_cascade.py predict --image I --stage1 S --out O   # cascade inference
python task2_lge/intensity_postproc.py --image I --seg O --out O2 --combine union  # optional
```
ROI = dilated-MYO bounding box (+margin), config `scar_cascade`. Cropping preserves
world coordinates (affine origin shifted). **No-scar patients produce empty ROI labels —
that is expected; keep scar-positive cases in any training subset.**

## Ground-truth scar mass
`Scar_Quality` in `dataset_lge.xlsx` (SAX sheet) **is** the GT scar mass in grams
— verified identical to `scar_volume(label 3) × 1.05 g/mL` (Pearson 1.0000).
Use it directly for the Task-2 vPCC / RAE metrics; exclude the 10 zero-scar
patients from RAE.

## Commands
```bash
python task2_lge/convert_to_nnunet.py
python scripts/verify_integrity.py --datasets Dataset021_LGE_SAX Dataset022_LGE_2CH Dataset023_LGE_4CH Dataset024_LGE_RAS
```
