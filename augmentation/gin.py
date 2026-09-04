# ============================================================================
# augmentation/gin.py
#
# Purpose:
#   GIN (Global INtensity non-linear augmentation) as a batchgeneratorsv2
#   transform. A randomly-initialized shallow conv network (random weights,
#   leaky-ReLU) is applied to the image to produce a smooth non-linear intensity
#   remap, then BLENDED with the original by a random coefficient and
#   renormalized. This simulates cross-vendor / cross-center intensity shifts
#   without changing anatomy — exactly what a multi-center CMR model needs.
#
#   Ref: Ouyang et al., "Causality-inspired Single-source Domain Generalization
#   for Medical Image Segmentation" (GIN/IPA), TMI 2022.
#
# Inputs:   image tensor (C, X, Y) or (C, X, Y, Z) [batchgeneratorsv2 contract].
# Outputs:  intensity-augmented image of identical shape; segmentation untouched.
# Pipeline: inserted into get_training_transforms by task*/trainers.py.
# ============================================================================
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

from batchgeneratorsv2.transforms.base.basic_transform import ImageOnlyTransform


def _rand_conv_weights(in_ch: int, out_ch: int, k: int, ndim: int,
                       device, dtype) -> torch.Tensor:
    """Kaiming-ish random conv kernel for 2D (k,k) or 3D (k,k,k)."""
    shape = (out_ch, in_ch) + (k,) * ndim
    w = torch.randn(shape, device=device, dtype=dtype)
    fan_in = in_ch * (k ** ndim)
    return w * (2.0 / fan_in) ** 0.5


class GINTransform(ImageOnlyTransform):
    """
    Apply a random shallow conv net to the image as a non-linear intensity remap.

    Args:
        n_layers:    number of conv layers in the random net.
        n_channels:  hidden channel width.
        kernel_size: conv kernel (odd; 1 = pointwise pure intensity map, 3 = mild
                     local context).
        blend_range: (lo, hi); blend coeff alpha ~ U(lo, hi):
                     out = alpha * gin(x) + (1 - alpha) * x.
        leaky_slope: negative slope of the leaky-ReLU nonlinearity.
    """

    def __init__(self, n_layers: int = 4, n_channels: int = 2, kernel_size: int = 3,
                 blend_range: Tuple[float, float] = (0.3, 1.0), leaky_slope: float = 0.2):
        super().__init__()
        self.n_layers = int(n_layers)
        self.n_channels = int(n_channels)
        self.kernel_size = int(kernel_size)
        self.blend_range = tuple(blend_range)
        self.leaky_slope = float(leaky_slope)

    def get_parameters(self, **data_dict) -> dict:
        lo, hi = self.blend_range
        return {"alpha": float(torch.rand(1).item() * (hi - lo) + lo),
                "seed": int(torch.randint(0, 2 ** 31 - 1, (1,)).item())}

    @staticmethod
    def _stats(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return x.mean(), x.std().clamp_min(1e-6)

    def _random_net(self, x: torch.Tensor) -> torch.Tensor:
        """Run the (C,*spatial) image through a fresh random conv net (no grad)."""
        ndim = x.ndim - 1                      # spatial dims (2 or 3)
        conv = F.conv2d if ndim == 2 else F.conv3d
        pad = self.kernel_size // 2
        C = x.shape[0]
        h = x.unsqueeze(0)                     # (1, C, *spatial)
        in_ch = C
        for i in range(self.n_layers):
            out_ch = self.n_channels if i < self.n_layers - 1 else C
            w = _rand_conv_weights(in_ch, out_ch, self.kernel_size, ndim, x.device, x.dtype)
            h = conv(h, w, padding=pad)
            if i < self.n_layers - 1:
                h = F.leaky_relu(h, self.leaky_slope)
            in_ch = out_ch
        return h.squeeze(0)                    # (C, *spatial)

    def _apply_to_image(self, img: torch.Tensor, **params) -> torch.Tensor:
        alpha = params["alpha"]
        # Deterministic per-call randomness so the same net is used within a sample.
        gen_state = torch.random.get_rng_state()
        torch.manual_seed(params["seed"])
        with torch.no_grad():
            in_mean, in_std = self._stats(img)
            gin = self._random_net(img)
            # Renormalize the GIN output to the input's intensity statistics.
            g_mean, g_std = self._stats(gin)
            gin = (gin - g_mean) / g_std * in_std + in_mean
            out = alpha * gin + (1.0 - alpha) * img
            # Final renorm to keep the per-image z-score scale nnU-Net expects.
            o_mean, o_std = self._stats(out)
            out = (out - o_mean) / o_std * in_std + in_mean
        torch.random.set_rng_state(gen_state)
        return out.to(img.dtype)
