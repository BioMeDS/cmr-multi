# `/output` format

> ⚠️ TODO(confirm-output-format): this is a PLACEHOLDER derived from the training
> data layout. Confirm the exact directory structure + `clinical_predictions.json`
> schema against the Codabench "Submission Format" page / Starting Kit, then update
> `docker/predict_entry.py` (it carries the same TODO marker).

## Directory layout
The entrypoint writes one mask per input case, mirroring the input view structure,
plus a single clinical JSON:

```
/output/
├── CINE_MULTI/
│   ├── SAX/<case_id>.nii.gz      # same affine + shape as the input image
│   ├── 2CH/<case_id>.nii.gz
│   └── 4CH/<case_id>.nii.gz
├── LGE_MULTI/
│   ├── SAX/<case_id>.nii.gz
│   ├── 2CH/<case_id>.nii.gz
│   ├── 4CH/<case_id>.nii.gz
│   └── RAS/<case_id>.nii.gz
└── clinical_predictions.json
```
Only views present in `/input` are produced (partial inputs are handled).

## Mask label conventions (network indices, per `structures.json`)
| View | labels |
|---|---|
| CINE SAX | 0 bg, 1 LV, 2 MYO, 3 RV |
| CINE 2CH | 0 bg, 1 LV, 2 MYO |
| CINE 4CH | 0 bg, 1 LV, 2 MYO, 3 RV, 4 LA, 5 RA |
| LGE SAX | 0 bg, 1 LV, 2 MYO, 3 SCAR, 4 RV |
| LGE 2CH | 0 bg, 1 LV, 2 MYO, 3 SCAR |
| LGE 4CH | 0 bg, 1 LV, 2 MYO, 3 SCAR, 4 RV |
| LGE RAS | 0 bg, 1 LA (LASC2018; "RAS" name is misleading) |

CINE masks are written in the **input's packed slice×phase geometry** — every input
frame is labelled (the entrypoint reassembles per-phase predictions back to `(H,W,S·T)`).

> If the challenge expects a DIFFERENT label scheme (e.g. its own raw IDs, or the
> CINE-SAX MYO/LV order), remap on the way out using each dataset's `structures.json`.
> This is the most likely thing to need adjusting from the Starting Kit.

## `clinical_predictions.json`
```json
{
  "task1_ejection_fraction": { "<case_id>": 62.3 },
  "task2_scar_mass_g":       { "<case_id>": 12.4 }
}
```
- `task2_scar_mass_g` — predicted scar mass (g) from LGE SAX = scar volume × 1.05.
  Validated: equals GT `Scar_Quality` (vPCC 1.0) when masks are correct.
- `task1_ejection_fraction` — **experimental/deferred** (EF not recoverable from masks
  by volumetry, Pearson 0.14; see `reports/01_findings.md`). Emitted for schema
  completeness; revisit once the intended EF computation is confirmed.
