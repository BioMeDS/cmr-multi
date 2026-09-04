# ============================================================================
# common/postprocess_anatomy.py
#
# Purpose:
#   Anatomy-aware post-processing primitives for segmentation masks, composed by
#   the task-specific postprocess.py into clinical rules. Operates on integer
#   label volumes (network indices) and ALWAYS preserves array geometry — the
#   caller writes results back with the original affine.
#
#   Primitives:
#     * largest_connected_component(per class) — drop spurious fragments,
#     * fill_holes (per class, 2D-slice or 3D),
#     * keep_components_near (remove fragments far from a reference mass),
#     * enforce_inside (e.g. LV cavity must sit within MYO) helpers.
#
# Inputs:   np.ndarray label volume + a structures map (index -> canonical name).
# Outputs:  cleaned label volume (same shape/dtype).
# Pipeline: milestone 4; used by task1_cine/postprocess.py & task2_lge/...
# ============================================================================
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
from scipy import ndimage


# ----------------------------------------------------------------------------
# Per-class binary helpers
# ----------------------------------------------------------------------------
def _binary(label: np.ndarray, idx: int) -> np.ndarray:
    return label == idx


def largest_cc(mask: np.ndarray, connectivity: int = 1) -> np.ndarray:
    """Return the single largest connected component of a binary mask."""
    if not mask.any():
        return mask
    structure = ndimage.generate_binary_structure(mask.ndim, connectivity)
    lab, n = ndimage.label(mask, structure=structure)
    if n <= 1:
        return mask
    sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
    keep = int(np.argmax(sizes)) + 1
    return lab == keep


def keep_n_largest_cc(mask: np.ndarray, n_keep: int, connectivity: int = 1) -> np.ndarray:
    """Keep the `n_keep` largest connected components (e.g. 2 atria)."""
    if not mask.any() or n_keep < 1:
        return mask
    structure = ndimage.generate_binary_structure(mask.ndim, connectivity)
    lab, n = ndimage.label(mask, structure=structure)
    if n <= n_keep:
        return mask
    sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
    keep = set(np.argsort(sizes)[::-1][:n_keep] + 1)
    return np.isin(lab, list(keep))


def fill_holes_2d(mask: np.ndarray, slice_axis: Optional[int] = None) -> np.ndarray:
    """Fill holes per 2D slice (default: along the smallest axis = through-plane)."""
    if mask.ndim == 2:
        return ndimage.binary_fill_holes(mask)
    axis = slice_axis if slice_axis is not None else int(np.argmin(mask.shape))
    out = np.moveaxis(mask, axis, 0).copy()
    for i in range(out.shape[0]):
        out[i] = ndimage.binary_fill_holes(out[i])
    return np.moveaxis(out, 0, axis)


def fill_holes_3d(mask: np.ndarray) -> np.ndarray:
    return ndimage.binary_fill_holes(mask)


# ----------------------------------------------------------------------------
# Label-volume level operations
# ----------------------------------------------------------------------------
def largest_component_per_class(label: np.ndarray, classes: Iterable[int],
                                connectivity: int = 1) -> np.ndarray:
    """
    For each class index in `classes`, keep only its largest connected component;
    removed voxels become background. Classes not listed are left untouched.
    """
    out = label.copy()
    for c in classes:
        m = _binary(label, c)
        if m.any():
            keep = largest_cc(m, connectivity)
            out[m & ~keep] = 0
    return out


def fill_class_holes(label: np.ndarray, classes: Iterable[int], mode: str = "2d") -> np.ndarray:
    """Fill holes inside each class region (holes are reassigned to that class)."""
    out = label.copy()
    filler = fill_holes_3d if mode == "3d" else fill_holes_2d
    for c in classes:
        m = _binary(label, c)
        if m.any():
            filled = filler(m)
            out[filled & (out == 0)] = c
    return out


def remove_fragments_far_from(label: np.ndarray, target_classes: Iterable[int],
                              reference_classes: Iterable[int],
                              max_distance_vox: float = 20.0,
                              connectivity: int = 1) -> np.ndarray:
    """
    Drop connected components of the target classes whose nearest voxel is farther
    than `max_distance_vox` from the union of the reference classes (e.g. remove
    RV/atria fragments far from the LV/MYO main mass).
    """
    ref = np.zeros(label.shape, dtype=bool)
    for c in reference_classes:
        ref |= _binary(label, c)
    if not ref.any():
        return label
    # Distance (in voxels) from every voxel to the nearest reference voxel.
    dist = ndimage.distance_transform_edt(~ref)
    out = label.copy()
    structure = ndimage.generate_binary_structure(label.ndim, connectivity)
    for c in target_classes:
        m = _binary(label, c)
        if not m.any():
            continue
        comp, n = ndimage.label(m, structure=structure)
        for k in range(1, n + 1):
            ck = comp == k
            if dist[ck].min() > max_distance_vox:
                out[ck] = 0
    return out


def enforce_label_inside(label: np.ndarray, inner: int, outer_ring: int,
                         fill_inner: bool = True) -> np.ndarray:
    """
    Topology helper: ensure the `inner` class (e.g. LV cavity) sits inside the
    `outer_ring` class (e.g. MYO). The enclosure is the filled epicardial disk
    (the myocardium together with the cavity it bounds), so a locally open ring
    -- common in SAX at the base and at the RV insertion -- does not cause the
    whole cavity to be treated as "outside" and deleted. Inner voxels outside
    this enclosure are removed; optionally, holes inside the ring become `inner`.
    """
    out = label.copy()
    ring = _binary(label, outer_ring)
    if not ring.any():
        return out
    inner_mask = _binary(label, inner)
    # Fill the myocardium TOGETHER with the cavity it bounds. Filling the ring
    # alone leaves an open C-shape unfilled, which would wrongly mark the entire
    # cavity as outside the ring and erase it.
    enclosed = fill_holes_2d(ring | inner_mask)
    # Remove stray inner voxels outside the epicardial enclosure.
    out[inner_mask & ~enclosed] = 0
    if fill_inner:
        holes = enclosed & ~ring                   # interior of the ring
        out[holes & (out == 0)] = inner
    return out


def confine_to_class(label: np.ndarray, target: int, within: int,
                     dilation_vox: int = 1, reassign_to: int = 0) -> np.ndarray:
    """
    Keep `target` voxels only where they fall within the `within` region
    (optionally dilated by `dilation_vox`). Out-of-region target voxels are set
    to `reassign_to` (default background). Used to confine SCAR inside MYO.
    """
    out = label.copy()
    region = _binary(label, within)
    if not region.any():
        return out
    if dilation_vox > 0:
        region = ndimage.binary_dilation(
            region, structure=ndimage.generate_binary_structure(label.ndim, 1),
            iterations=dilation_vox)
    tgt = _binary(label, target)
    out[tgt & ~region] = reassign_to
    return out


def trim_spurious_end_slices(label: np.ndarray, classes: Iterable[int], slice_axis: int = 2,
                             area_ratio: float = 0.15, max_abs: Optional[int] = None) -> np.ndarray:
    """Remove a class from a basal/apical END slice (the first/last slice where it
    appears along `slice_axis`) when that slice's in-plane area is < `area_ratio`
    of its inward neighbour. Such a spurious partial-volume slice inflates the
    Hausdorff distance by ~one slice thickness (~8 mm on SAX) while barely moving
    Dice/ASD. Peels inward while the ratio stays below threshold (catches a second
    over-extended slice) but preserves legitimate apical taper (neighbour ratio
    typically >0.3). `max_abs` optionally restricts trimming to slices whose area
    is <= that absolute voxel count (extra safety against clipping real tissue)."""
    out = label.copy()
    n = out.shape[slice_axis]
    if n < 3:
        return out
    for c in classes:
        m = (out == c)
        if not m.any():
            continue
        areas = np.array([int(np.take(m, s, axis=slice_axis).sum()) for s in range(n)])
        nz = np.where(areas > 0)[0]
        if len(nz) < 3:                       # need an interior slice to compare against
            continue
        lo, hi = int(nz[0]), int(nz[-1])
        clear = []
        i = lo
        while i < hi and areas[i] < area_ratio * areas[i + 1] and (max_abs is None or areas[i] <= max_abs):
            clear.append(i); i += 1
        j = hi
        while j > lo and areas[j] < area_ratio * areas[j - 1] and (max_abs is None or areas[j] <= max_abs):
            clear.append(j); j -= 1
        for s in clear:
            sl = tuple(s if d == slice_axis else slice(None) for d in range(out.ndim))
            blk = out[sl]
            blk[blk == c] = 0                 # drop this class from the spurious end slice
    return out


def apply_rules(label: np.ndarray, structures: Dict[int, str], rules: List[dict]) -> np.ndarray:
    """
    Apply a sequence of declarative rules (so tasks configure post-processing
    without code). Each rule is a dict: {"op": <name>, ...op-specific args using
    CANONICAL names}. Supported ops:
        largest_cc        : {"classes": [names]}
        fill_holes        : {"classes": [names], "mode": "2d"|"3d"}
        remove_far        : {"targets": [names], "reference": [names], "max_dist": float}
        inside            : {"inner": name, "outer": name}
        keep_n_largest    : {"class": name, "n": int}
        confine           : {"class": name, "within": name, "dilation": int}
        trim_end_slices   : {"classes": [names], "area_ratio": float, "max_abs": int, "slice_axis": int}
    Unknown canonical names are skipped silently (e.g. SCAR absent).
    """
    name_to_idx = {v: k for k, v in structures.items()}

    def idxs(names):
        return [name_to_idx[n] for n in names if n in name_to_idx]

    out = label
    for rule in rules:
        op = rule["op"]
        if op == "largest_cc":
            out = largest_component_per_class(out, idxs(rule["classes"]))
        elif op == "fill_holes":
            out = fill_class_holes(out, idxs(rule["classes"]), mode=rule.get("mode", "2d"))
        elif op == "remove_far":
            out = remove_fragments_far_from(out, idxs(rule["targets"]), idxs(rule["reference"]),
                                            max_distance_vox=rule.get("max_dist", 20.0))
        elif op == "inside":
            if rule["inner"] in name_to_idx and rule["outer"] in name_to_idx:
                out = enforce_label_inside(out, name_to_idx[rule["inner"]],
                                           name_to_idx[rule["outer"]])
        elif op == "keep_n_largest":
            if rule["class"] in name_to_idx:
                m = _binary(out, name_to_idx[rule["class"]])
                keep = keep_n_largest_cc(m, int(rule["n"]))
                out = out.copy()
                out[m & ~keep] = 0
        elif op == "confine":
            if rule["class"] in name_to_idx and rule["within"] in name_to_idx:
                out = confine_to_class(out, name_to_idx[rule["class"]],
                                       name_to_idx[rule["within"]],
                                       dilation_vox=int(rule.get("dilation", 1)))
        elif op == "trim_end_slices":
            out = trim_spurious_end_slices(out, idxs(rule["classes"]),
                                           slice_axis=int(rule.get("slice_axis", 2)),
                                           area_ratio=float(rule.get("area_ratio", 0.15)),
                                           max_abs=rule.get("max_abs"))
        else:
            raise ValueError(f"unknown postprocess op: {op}")
    return out
