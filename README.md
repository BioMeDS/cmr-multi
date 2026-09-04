# CMR-MULTI — Approach A: nnU-Net v2 per-view specialists

Cardiac MRI segmentation and clinical quantification for the **CMR-MULTI
Challenge**, held with MICCAI 2026. This branch holds **Approach A**, one of the
two backbones compared in the accompanying paper.

The design is *per-view specialisation*: rather than one network covering every
sequence and view, each sequence × view combination is a separate model with its
own label set and its own 2D/3D choice. Views differ enough — a short-axis ring,
a four-chamber plane, an atrial stack — that a single label configuration forces
conflicts between them.

## Branches

| branch | contents |
|---|---|
| `mednext` | MedNeXt per-view specialists — 3D short-axis, 2D long-axis (default branch) |
| `nnunet` | **this one.** nnU-Net v2 with the residual-encoder "L" planner |
| `main` | challenge data and docs, managed with DataLad / git-annex |

The dataset is **not** on this branch. It lives on `main`, managed with
[DataLad](https://www.datalad.org/) and git-annex:

```bash
datalad clone https://github.com/BioMeDS/cmr-multi
cd cmr-multi && datalad get data
```

Then point this branch's data path at that checkout (see Configuration below).

Approach B scored higher (0.67 against 0.6027 on the challenge validation
leaderboard). The paper attributes that margin to scar handling and
ejection-fraction recovery rather than to the backbone itself.

## What this approach does

nnU-Net v2 with the `nnUNetPlannerResEncL` preset self-configures patch size,
spacing, normalisation and network depth from each dataset's image statistics.
Three components extend that engine.

**Cine temporal decoding.** The Cine files pack slice and cardiac-phase
dimensions into one storage axis, slice-major: an axis of length `S·T` holds `S`
slices across `T` phases. Training a 3D model on the packed array directly would
treat different cardiac phases as spatial neighbours. This approach recovers the
period `T` per case from the **autocorrelation of consecutive frames**, reshapes
to `(H, W, S, T)`, and emits per-phase 3D stacks with slice spacing corrected to
`header_spacing × T`. See `common/cine_temporal.py`.

**Cross-vendor intensity augmentation.** Two image-only augmentations simulate
scanner and centre shifts, applied after the default augmentations and never to
the segmentation: a global intensity non-linear transform (GIN) blending a
randomly-initialised convolutional remap with the original at
`α ~ U(0.3, 1.0)`, and histogram matching against a reference bank drawn across
the training images. The metadata workbooks carry no vendor field, so the bank
is built across all training images rather than per-vendor. See `augmentation/`.

**Scar cascade.** Myocardial scar is small, sparse and often absent, and a single
multi-class model under-segments it. A second binary scar model
(`Dataset025_LGE_SCAR_ROI`) trains on regions cropped to the dilated myocardium
with a compound Dice + top-k cross-entropy loss (k=10) and raised foreground
oversampling. At inference the crop comes from the stage-one myocardium and the
result is confined to it. See `task2_lge/stage2_scar_cascade.py`.

## Known limitation — read before reusing the scar settings

This approach also includes an **intensity-based scar refinement**: within the
predicted myocardium, an *n*-standard-deviation rule marks voxels brighter than
`μ_remote + n·σ_remote` as scar, with a full-width-half-maximum variant. Two
config keys control how it is used:

```yaml
intensity_postproc:
  combine: "dl"               # segmentation keeps the learned scar
  mass_from_intensity: true   # but reported scar MASS comes from an FWHM burden
```

**A controlled ablation in the paper found this refinement harmful.** Applied to
ground-truth scar on the 30 scar-bearing training cases, the rules delete most of
what they are given: the 5-SD rule retains **12.7%** of true scar pooled by volume
and wipes out twelve cases entirely, and the scar-in-myocardium constraint retains
**51.7%**. On challenge validation, `mass_from_intensity: true` collapses the scar
mass volumetric correlation to **0.12**, against **0.47** when the learned scar is
kept — the single largest term in the gap between the two approaches.

The optimistic `vPCC 0.32 → 0.69` comment beside `mass_from_intensity` in
`config.yaml` reflects an early cross-validation reading that the validation set
did not bear out. It is left in place so the submitted configuration stays
reproducible, but **set `mass_from_intensity: false` for any new work.**

Approach B's ablation scripts reproduce all of these numbers from ground truth.

## Datasets

nnU-Net dataset IDs and label maps are defined once, in `config.yaml`; nothing is
duplicated in Python.

| dataset | dim | labels |
|---|---|---|
| `Dataset011_CINE_SAX` | 3d | background, LV, MYO, RV |
| `Dataset012_CINE_2CH` | 2d | background, LV, MYO |
| `Dataset013_CINE_4CH` | 2d | background, LV, MYO, RV, LA, RA |
| `Dataset021_LGE_SAX` | 3d | background, LV, MYO, SCAR, RV |
| `Dataset022_LGE_2CH` | 2d | background, LV, MYO, SCAR |
| `Dataset023_LGE_4CH` | 2d | background, LV, MYO, SCAR, RV |
| `Dataset024_LGE_RAS` | 3d | background, atrium |
| `Dataset025_LGE_SCAR_ROI` | 3d | background, SCAR (cascade stage 2) |

Trained for 250 epochs over 5 folds.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requires a CUDA GPU. The `nnUNetPlannerResEncL` preset is sized for roughly 24 GB;
the 3D datasets were trained on an RTX 4090.

## Configuration

Everything is read from [`config.yaml`](config.yaml) through
`common.config.load_config()`. No path or dataset ID is hardcoded in the Python.
Paths may be absolute or relative to the repository root.

```yaml
paths:
  data_root:           "../cmr-multi/data/train"
  nnUNet_raw:          "../nnunet/nnUNet_raw"
  nnUNet_preprocessed: "../nnunet/nnUNet_preprocessed"
  nnUNet_results:      "../nnunet/nnUNet_results"
compute:
  gpu_id: 0
```

The nnU-Net working directories are kept **outside** the repository — training
writes tens of GB of unpacked arrays and checkpoints. Point them at a volume with
room.

## Workflow

```bash
make help              # list all targets

make inspect           # shapes, spacings, labels, mismatches
make convert           # -> nnU-Net raw format (Cine + LGE)
make integrity         # verify the conversion
make splits            # stratified 5-fold CV splits
make hist-bank         # histogram-matching reference banks
make plan              # nnU-Net planning + preprocessing

# Training. Runs all 7 stage-1 datasets plus the scar cascade, skipping folds
# whose checkpoint_final.pth already exists, so it resumes safely after a crash.
# An *interrupted* fold restarts from scratch — run inside tmux.
scripts/run_pipeline_5fold.sh          # folds 0..4
scripts/run_pipeline_5fold.sh 1 2 3    # specific folds

make predict
make evaluate
make test              # unit tests
```

Override the interpreter or results location without editing anything:

```bash
PYTHON=/path/to/.venv/bin/python NNUNET_RESULTS=/data/results \
  scripts/run_pipeline_5fold.sh
```

## Repository layout

```
common/            config loading, io, splits, nnU-Net conversion/run/predict
                   wrappers, label harmonisation, Cine temporal decoding,
                   anatomical post-processing, metrics
augmentation/      GIN intensity transform, histogram matching
task1_cine/        Cine conversion, training, prediction, post-processing, LVEF
task2_lge/         LGE equivalents, scar cascade, intensity refinement
scripts/           numbered pipeline entry points + drivers
tests/             unit tests
config.yaml        single source of truth for paths, datasets, labels, params
```

The container build context used for the challenge submission is not included in
this branch; `scripts/build_docker.sh`, `push_docker.sh`, `test_docker_local.sh`
and `export_weights.py` therefore reference a `docker/` directory that is not
present here.

## Data

The challenge dataset (images, annotations and metadata workbooks) is **not**
distributed here. It is available from the challenge organisers under their terms
of participation. Set `paths.data_root` to your copy.

Two things about the data are worth knowing before you start:

- **Cine volumes are stored 3D, not 4D** — `(X, Y, slices·timepoints)`, packed
  slice-major. See the temporal decoding note above.
- **The `LVEF` column in `dataset_train.xlsx` does not match ejection fraction
  computed volumetrically from the annotations** (no meaningful correlation,
  r < 0.2, on the training set). Derive EF from the masks; do not validate
  against that column.

## Licence

Apache License 2.0 — see [`LICENSE`](LICENSE). This project builds on
nnU-Net (Copyright DKFZ, Apache-2.0), which is installed as a dependency
rather than redistributed here.

## Citation

If you use this code, please cite the accompanying paper (MWM @ MICCAI 2026).
Full details, including the scar ablation and the backbone comparison, are in the
paper and its supplementary material.
