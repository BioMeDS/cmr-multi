"""Test-time augmentation (TTA) and softmax ensembling.

Each TTA transform must be invertible so per-view softmax maps can be warped
back into the original orientation before averaging. Transforms act on the two
in-plane spatial axes (0, 1) of a ``(X, Y, Z)`` volume; the through-plane axis
is left untouched. Probability maps are ``(C, X, Y, Z)``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)

# in-plane axes for a (X, Y, Z) volume; for (C, X, Y, Z) probs add 1.
_AX = (0, 1)


@dataclass(frozen=True)
class TTATransform:
    """An invertible geometric transform and its inverse."""

    name: str
    forward: Callable[[np.ndarray], np.ndarray]
    inverse: Callable[[np.ndarray], np.ndarray]


def _identity() -> TTATransform:
    return TTATransform("identity", lambda a: a, lambda a: a)


def _build(name: str, spatial_axes: tuple[int, int]) -> TTATransform:
    a0, a1 = spatial_axes
    if name == "flip_lr":
        return TTATransform(name, lambda a: np.flip(a, a0), lambda a: np.flip(a, a0))
    if name == "flip_ud":
        return TTATransform(name, lambda a: np.flip(a, a1), lambda a: np.flip(a, a1))
    if name == "rot90":
        return TTATransform(name,
                            lambda a: np.rot90(a, 1, axes=spatial_axes),
                            lambda a: np.rot90(a, -1, axes=spatial_axes))
    if name == "rot180":
        return TTATransform(name,
                            lambda a: np.rot90(a, 2, axes=spatial_axes),
                            lambda a: np.rot90(a, -2, axes=spatial_axes))
    if name == "rot270":
        return TTATransform(name,
                            lambda a: np.rot90(a, 3, axes=spatial_axes),
                            lambda a: np.rot90(a, -3, axes=spatial_axes))
    raise ValueError(f"Unknown TTA transform: {name}")


class TTAEnsembler:
    """Apply TTA transforms and average softmax maps across views and folds."""

    def __init__(self, transforms: list[str], include_identity: bool = True) -> None:
        self.names = (["identity"] if include_identity else []) + list(transforms)

    def transforms_for_volume(self) -> list[TTATransform]:
        """TTA transforms acting on a ``(X, Y, Z)`` image volume."""
        return [_identity() if n == "identity" else _build(n, _AX) for n in self.names]

    def transforms_for_probs(self) -> list[TTATransform]:
        """TTA transforms acting on a ``(C, X, Y, Z)`` probability map."""
        return [_identity() if n == "identity" else _build(n, (1, 2)) for n in self.names]

    def average(self, prob_maps: list[np.ndarray]) -> np.ndarray:
        """Average a list of ``(C, X, Y, Z)`` softmax maps."""
        if not prob_maps:
            raise ValueError("no probability maps to average")
        stacked = np.stack(prob_maps, axis=0)
        return stacked.mean(axis=0)

    def predict_with_tta(
        self,
        image: np.ndarray,
        infer_fn: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """Run ``infer_fn`` over each TTA view and average back-warped softmaxes.

        Args:
            image: ``(X, Y, Z)`` input volume.
            infer_fn: Maps a transformed volume -> ``(C, X', Y', Z)`` softmax.

        Returns:
            Averaged ``(C, X, Y, Z)`` softmax in the original orientation.
        """
        vol_tfms = self.transforms_for_volume()
        prob_tfms = self.transforms_for_probs()
        maps: list[np.ndarray] = []
        for vt, pt in zip(vol_tfms, prob_tfms):
            aug = vt.forward(image)
            probs = infer_fn(aug)
            maps.append(pt.inverse(probs))
        return self.average(maps)


def ensemble_folds(fold_softmaxes: list[np.ndarray]) -> np.ndarray:
    """Average softmax maps across folds, returning a ``(C, X, Y, Z)`` map."""
    if not fold_softmaxes:
        raise ValueError("no fold predictions to ensemble")
    return np.stack(fold_softmaxes, axis=0).mean(axis=0)


def softmax_to_segmentation(probs: np.ndarray) -> np.ndarray:
    """Argmax over the channel axis -> integer label map (uint8)."""
    return np.argmax(probs, axis=0).astype(np.uint8)
