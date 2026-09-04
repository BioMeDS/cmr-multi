# ============================================================================
# common/cine_temporal.py
#
# Purpose:
#   Decode the CINE slice x phase packing (verified milestone 1). CINE files
#   store axis 2 as SLICE-MAJOR  frame = slice * T + phase, with T (#phases)
#   auto-detected per case from consecutive-frame image autocorrelation.
#   This lets us:
#     * reshape a CINE SAX volume (H,W,S*T) -> (H,W,S,T) for per-phase 3D cases,
#     * iterate 2D frames (the 2D fallback),
#     * parse the messy LVEF percent strings.
#
#   ⚠️ LVEF NOTE: volumetric ED/ES decoding did NOT reproduce the xlsx LVEF
#   (Pearson 0.14, see reports/01_findings.md). `ed_es_phase_indices` and the
#   EF helpers are provided for experimentation but the EF CLINICAL METRIC IS
#   DEFERRED — do not rely on it for scoring until the layout is clarified.
#
# Inputs:   a CINE image array (for period detection) + matching label array.
# Outputs:  phase period T, per-phase stacks, 2D frames, parsed LVEF.
# Pipeline: used by task1_cine/convert_to_nnunet.py (SAX modes) and (later)
#           task1_cine/clinical_metrics.py.
# ============================================================================
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


# ----------------------------------------------------------------------------
# Phase-period detection
# ----------------------------------------------------------------------------
def detect_phase_period(
    image: np.ndarray,
    min_phases: int = 8,
    max_phase_fraction: float = 0.5,
) -> int:
    """
    Detect the number of cardiac phases T for a CINE volume whose axis 2 packs
    slice*phase (slice-major). Within one slice, consecutive frames (same slice,
    next phase) are very similar; at each slice boundary (every T frames) the
    image jumps. The autocorrelation of the consecutive-frame difference signal
    therefore peaks at lag T. We restrict T to integer divisors of n so the
    volume reshapes exactly.

    Args:
        image:  (H,W,n) CINE array; n = S*T.
        min_phases: smallest plausible T.
        max_phase_fraction: T <= n * this (so #slices >= 1/this).
    Returns:
        T (number of phases). Falls back to the nearest divisor of n to 25 if no
        clear autocorrelation peak (25 is the modal phase count in this dataset).
    """
    n = image.shape[2]
    divisors = [d for d in range(min_phases, int(n * max_phase_fraction) + 1) if n % d == 0]
    if not divisors:
        return n  # cannot factor; treat as a single block

    f = image.reshape(-1, n).astype(np.float32)
    f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    d = np.abs(np.diff(f, axis=1)).mean(0)        # length n-1
    dd = d - d.mean()
    ac = np.correlate(dd, dd, mode="full")[n - 2:]
    ac = ac / (ac[0] + 1e-12)

    best = max(divisors, key=lambda T: ac[T] if T < len(ac) else -1.0)
    # If the best peak is weak, prefer the divisor closest to 25.
    if best >= len(ac) or ac[best] < 0.3:
        best = min(divisors, key=lambda T: abs(T - 25))
    return int(best)


@dataclass
class CineDecode:
    """Result of decoding a CINE volume's slice x phase packing."""

    n_slices: int          # S
    n_phases: int          # T
    slice_major: bool      # True: frame = slice*T + phase

    def reshape(self, vol: np.ndarray) -> np.ndarray:
        """(H,W,S*T) -> (H,W,S,T)."""
        H, W, n = vol.shape
        assert n == self.n_slices * self.n_phases, "shape mismatch in CINE reshape"
        if self.slice_major:
            return vol.reshape(H, W, self.n_slices, self.n_phases)
        return vol.reshape(H, W, self.n_phases, self.n_slices).transpose(0, 1, 3, 2)


def decode_cine(image: np.ndarray, **kw) -> CineDecode:
    """Detect T and return a CineDecode for a CINE volume (slice-major assumed)."""
    T = detect_phase_period(image, **kw)
    n = image.shape[2]
    S = n // T
    return CineDecode(n_slices=S, n_phases=T, slice_major=True)


# ----------------------------------------------------------------------------
# Phase selection for conversion
# ----------------------------------------------------------------------------
def select_phase_indices(T: int, mode: str = "n_uniform", n_uniform: int = 3) -> List[int]:
    """
    Choose which phase indices to emit per CINE case.

    Args:
        mode: "all" -> every phase; "n_uniform" -> `n_uniform` evenly spaced
              phases; an int-like string/number -> that many evenly spaced.
    """
    if mode == "all":
        return list(range(T))
    k = n_uniform if mode == "n_uniform" else int(mode)
    k = max(1, min(k, T))
    return [int(round(i)) for i in np.linspace(0, T - 1, k)]


def phase_stack(vol4d: np.ndarray, phase: int) -> np.ndarray:
    """Extract a single-phase 3D stack (H,W,S) from a decoded (H,W,S,T) array."""
    return vol4d[:, :, :, phase]


def iter_2d_frames(vol: np.ndarray):
    """Yield (frame_index, 2D slice) for the 2D-fallback conversion mode."""
    for k in range(vol.shape[2]):
        yield k, vol[:, :, k]


# ----------------------------------------------------------------------------
# LVEF parsing + (experimental, DEFERRED) EF helpers
# ----------------------------------------------------------------------------
def parse_lvef(value: object) -> Optional[float]:
    """
    Parse the messy CINE-SAX LVEF strings: '53.27%', '51.0 %', '84%' -> float.
    Returns None if unparseable.
    """
    if value is None:
        return None
    s = re.sub(r"[^0-9.]", "", str(value))
    try:
        return float(s) if s else None
    except ValueError:
        return None


def ed_es_phase_indices(lv_cavity_volume_per_phase: np.ndarray) -> Tuple[int, int]:
    """
    EXPERIMENTAL / DEFERRED. Given whole-heart LV-cavity volume per phase,
    return (ED index = argmax, ES index = argmin). Does NOT currently reproduce
    the clinical LVEF (see module header) — kept for future experiments.
    """
    return int(np.argmax(lv_cavity_volume_per_phase)), int(np.argmin(lv_cavity_volume_per_phase))
