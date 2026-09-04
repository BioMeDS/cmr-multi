# `common/` — shared core

Engine-agnostic building blocks used by both tasks. No hard-coded paths or
dataset IDs — everything flows from `config.yaml` via `config.py`.

| Module | Responsibility |
|---|---|
| `config.py` | Load `config.yaml`; resolve repo-relative paths; expose `Config` with view/dataset accessors; `export_nnunet_env()` sets the three nnU-Net env vars. |
| `io.py` | NIfTI read/write that **always preserves affine + spacing**. `Volume` carries `voxel_volume_mm3`; `voxel_volume_ml()` for clinical metrics. Never resamples. |
| `label_harmonization.py` | §5 raw→network remap as data (incl. **CINE-SAX swap** and **RAS→LA**). `remap_to_network()`, `verify_labels()` (asserts label sets + loud SAX-swap ring/hole check), `structures.json` content. |
| `cine_temporal.py` | Decode the CINE **slice×phase** packing. `detect_phase_period()` (autocorrelation), `decode_cine()` → `(H,W,S,T)`, phase selection, `parse_lvef()`. ⚠️ EF helpers are **deferred** (volumetric decode did not validate — see `reports/01_findings.md`). |
| `nnunet_convert.py` | Build nnU-Net raw datasets: xlsx pairing, harmonization, CINE per-phase stacks with **corrected slice spacing** (`ax2_spacing × T`) or 2D-frame fallback, plain LGE pass-through, `dataset.json`/`structures.json`/`case_to_patient.json`. |
| `splits.py` | Deterministic **patient-grouped** 5-fold (no phase/frame leakage) → nnU-Net `splits_final.json`. |

## How they connect
```
config.yaml ─► config.Config
                 │
   io ◄──────────┤ (load/save NIfTI, spacing)
   label_harmonization ◄─ config (raw→net maps)
   cine_temporal ◄─ config (T detection, phase select)
                 ▼
   nnunet_convert ─► nnUNet_raw/<Dataset>/  (uses io+labels+cine)
                 ▼
   splits ─► splits_final.json  (uses case_to_patient.json)
```

## Self-tests
```bash
.venv/bin/python -m common.config                # resolved paths
.venv/bin/python -m common.label_harmonization   # per-dataset maps + swap check
.venv/bin/python -m common.splits                # leakage-free fold demo
```

## Key verified facts (milestone 1)
- CINE SAX labels are swapped: raw 1=MYO, 2=LV, 3=RV → harmonized 1=LV, 2=MYO, 3=RV.
- RAS = **left** atrium (LASC2018) → canonical `LA`.
- CINE axis 2 packs slice×phase, slice-major; real slice thickness ≈ `header_ax2_spacing × T`.
- `Scar_Quality` (LGE xlsx) **is** GT scar mass in grams (Pearson 1.0 vs labels).
- CINE LVEF is **not** recoverable from masks by volumetry (EF metric deferred).
