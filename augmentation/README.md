# `augmentation/` — cross-vendor domain augmentation

Multi-center CMR means the model must survive scanner/vendor intensity shifts.
These two batchgeneratorsv2-compatible transforms simulate that, and are injected
into nnU-Net's training pipeline by `task*/trainers.py` (after the default augs,
before the deep-supervision downsampling).

| Module | Transform | What it does |
|---|---|---|
| `gin.py` | `GINTransform` | Runs the image through a **randomly-initialized shallow conv net** (leaky-ReLU) → a smooth non-linear intensity remap, blended with the original by `alpha ~ U(blend_range)`, then renormalized to the input's z-score. New random weights every call. Works on 2D `(C,X,Y)` and 3D `(C,X,Y,Z)`. |
| `histogram_matching.py` | `HistogramMatchingTransform` | Randomly matches the image histogram to a **reference** from a per-dataset bank (`skimage.exposure.match_histograms`). No-op if the bank is missing. |

Both are `ImageOnlyTransform`s — they never touch the segmentation.

## Reference banks
`build_reference_bank()` samples foreground intensities from reference images into
a 1D template; `scripts/build_hist_bank.py` writes `<bank_dir>/<Dataset>.npz`
(`bank_dir` from `config.yaml`). Trainers auto-load the bank for their dataset.
Ideally one reference per vendor/center — the xlsx has no vendor column, so we
sample across training images.

## Config (`config.yaml: augmentation`)
```yaml
gin: {enabled: true, n_layers: 4, n_channels: 2, blend_alpha_range: [0.3, 1.0], p: 0.5}
histogram_matching: {enabled: true, p: 0.3, bank_dir: "../nnunet/hist_banks"}
```

## Usage
```bash
python scripts/build_hist_bank.py --datasets Dataset021_LGE_SAX   # optional, recommended
# trainers insert GIN+HM automatically; nothing else to wire.
```

Quick functional check:
```python
import torch; from augmentation.gin import GINTransform
out = GINTransform()(image=torch.randn(1,64,64)*50+100)["image"]   # same shape, finite
```
