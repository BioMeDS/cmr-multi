# `task1_cine/` — Cine multi-view segmentation + (deferred) LVEF

Task 1: segment LV / MYO / RV / LA / RA across the Cine views and (eventually)
quantify LVEF. Engine = nnU-Net v2 ResEnc.

## Datasets
| nnU-Net dataset | dim | nnU-Net config | structures (net idx) |
|---|---|---|---|
| `Dataset011_CINE_SAX` | per-phase 3D stacks | `3d_fullres` | 1:LV 2:MYO 3:RV |
| `Dataset012_CINE_2CH` | per-phase stacks (S≈3) | `2d` | 1:LV 2:MYO |
| `Dataset013_CINE_4CH` | per-phase stacks (S≈3) | `2d` | 1:LV 2:MYO 3:RV 4:LA 5:RA |

All CINE files pack **slice×phase** in axis 2; the converter decodes this and
emits per-phase 3D stacks with corrected slice spacing. SAX also supports a
`2d_frames` fallback (`config.yaml: cine_temporal.sax_mode`) for ablation.

## Modules
| File | Role |
|---|---|
| `convert_to_nnunet.py` | CLI: build Dataset011/012/013 (wraps `common.nnunet_convert`). |

> Coming in later milestones: `trainers.py` (GIN + histogram-matching transforms),
> `train.py` / `predict.py` (nnU-Net CLI wrappers), `postprocess.py`,
> `clinical_metrics.py` (LVEF — **deferred**, see `reports/01_findings.md`).

## Commands
```bash
make data                                   # ensure data is linked
python task1_cine/convert_to_nnunet.py      # all 3 CINE datasets
python task1_cine/convert_to_nnunet.py --datasets Dataset011_CINE_SAX --limit 3   # smoke
python scripts/verify_integrity.py --datasets Dataset011_CINE_SAX Dataset012_CINE_2CH Dataset013_CINE_4CH
```

## ⚠️ LVEF status
The clinical LVEF metric is **deferred**: predicted EF from the masks does not
correlate with the xlsx `LVEF` column (Pearson 0.14) by any volumetric method.
Segmentation is fully functional; EF awaits clarification of the intended
computation / temporal layout (challenge Starting Kit).
