# ============================================================================
# augmentation/histogram_matching.py
#
# Purpose:
#   Cross-vendor intensity augmentation by histogram matching. At conversion
#   time we build a small BANK of reference intensity distributions (ideally one
#   per vendor/center; here sampled across training images since the xlsx has no
#   vendor column). As augmentation, a training image's histogram is randomly
#   matched to a bank reference (skimage.exposure.match_histograms). This makes
#   the model robust to scanner/site intensity profiles.
#
# Inputs:   image tensor (C, X, Y[, Z]); a reference bank (.npz of 1D samples).
# Outputs:  histogram-matched image; segmentation untouched.
# Pipeline: bank built by build_reference_bank(); transform used in trainers.
# ============================================================================
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from skimage.exposure import match_histograms

from batchgeneratorsv2.transforms.base.basic_transform import ImageOnlyTransform


# ----------------------------------------------------------------------------
# Reference bank
# ----------------------------------------------------------------------------
def build_reference_bank(image_paths: List[Path], out_path: Path,
                         n_samples: int = 4096, seed: int = 42) -> Path:
    """
    Build a reference intensity bank from a list of image NIfTI paths. For each
    image we store `n_samples` foreground (non-zero) intensity samples. Saved as
    a compressed .npz with one 1D array per reference.

    The 1D layout is intentional: match_histograms only cares about the value
    distribution, so a reference can be reshaped to any ndim at apply time.
    """
    import nibabel as nib
    rng = np.random.RandomState(seed)
    refs = {}
    for i, p in enumerate(image_paths):
        arr = np.asanyarray(nib.load(str(p)).dataobj).astype(np.float32).ravel()
        fg = arr[arr > arr.mean() * 0.1]              # crude foreground
        if fg.size == 0:
            fg = arr
        idx = rng.randint(0, fg.size, size=min(n_samples, fg.size))
        refs[f"ref_{i:04d}"] = np.sort(fg[idx]).astype(np.float32)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **refs)
    return out_path


def load_reference_bank(path: Path) -> List[np.ndarray]:
    data = np.load(path)
    return [data[k] for k in data.files]


# ----------------------------------------------------------------------------
# Transform
# ----------------------------------------------------------------------------
class HistogramMatchingTransform(ImageOnlyTransform):
    """
    Randomly match the image histogram to a reference drawn from the bank.

    Args:
        references: list of 1D reference intensity arrays (from load_reference_bank).
                    If None/empty, the transform is a no-op (safe default).
    """

    def __init__(self, references: Optional[List[np.ndarray]] = None):
        super().__init__()
        self.references = references or []

    def get_parameters(self, **data_dict) -> dict:
        if not self.references:
            return {"ref_idx": -1}
        return {"ref_idx": int(torch.randint(0, len(self.references), (1,)).item())}

    def _apply_to_image(self, img: torch.Tensor, **params) -> torch.Tensor:
        idx = params["ref_idx"]
        if idx < 0:
            return img
        ref1d = self.references[idx]
        x = img.detach().cpu().numpy()
        in_mean, in_std = float(x.mean()), float(x.std() + 1e-6)
        matched = np.empty_like(x)
        for c in range(x.shape[0]):
            # match_histograms needs reference.ndim == image.ndim; reshape the 1D
            # reference into the channel's spatial ndim with singleton extra dims.
            sp_ndim = x[c].ndim
            ref = ref1d.reshape((-1,) + (1,) * (sp_ndim - 1))
            matched[c] = match_histograms(x[c], ref)
        # Restore the per-image z-score statistics nnU-Net normalization expects.
        m_mean, m_std = float(matched.mean()), float(matched.std() + 1e-6)
        matched = (matched - m_mean) / m_std * in_std + in_mean
        return torch.from_numpy(matched).to(img.device, img.dtype)
