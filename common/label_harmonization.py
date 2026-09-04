# ============================================================================
# common/label_harmonization.py
#
# Purpose:
#   Turn the raw annotation integers (which differ per view, and are SWAPPED in
#   CINE SAX) into the per-dataset consecutive 0..N-1 scheme nnU-Net trains on,
#   while preserving canonical semantics (LV/MYO/RV/LA/RA/SCAR) for metrics and
#   cross-view logic. All mappings come from `config.yaml` (§5 table) — nothing
#   is hard-coded here.
#
#   Key correctness points (verified in milestone 1, see reports/01_findings.md):
#     * CINE SAX is swapped: raw 1=MYO, 2=LV, 3=RV  ->  net 1=LV, 2=MYO, 3=RV.
#     * RAS is LEFT atrium (LASC2018) -> canonical LA, not RA.
#     * SCAR may be ABSENT in a case (no-scar patients) — that is valid.
#
# Inputs:   a Config + per-dataset raw_to_canonical / network_labels.
# Outputs:  remap(...) arrays; verify_labels(...) diagnostics; structures.json.
# Pipeline: used by both convert_to_nnunet.py and by metrics/ensembling.
# ============================================================================
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from .config import Config
from .io import load_label


@dataclass
class LabelMap:
    """Resolved label mapping for one nnU-Net dataset."""

    dataset: str
    raw_to_canonical: Dict[int, str]        # raw annotation int -> canonical name
    network_labels: Dict[int, str]          # network index -> canonical name (0=background)

    @property
    def canonical_to_network(self) -> Dict[str, int]:
        return {name: idx for idx, name in self.network_labels.items()}

    @property
    def raw_to_network(self) -> Dict[int, int]:
        """raw annotation int -> network index (the array remap), incl. 0->0."""
        c2n = self.canonical_to_network
        mapping = {0: 0}
        for raw, canon in self.raw_to_canonical.items():
            if canon not in c2n:
                raise KeyError(f"{self.dataset}: canonical '{canon}' not in network_labels")
            mapping[int(raw)] = c2n[canon]
        return mapping

    @property
    def network_to_raw(self) -> Dict[int, int]:
        """network index -> raw annotation int (inverse of raw_to_network), incl. 0->0.

        This is the SUBMISSION mapping: our models predict in network-index order
        (consecutive, with the CINE-SAX swap undone), but the challenge ground truth
        / submission spec uses the original raw annotation integers. Identity for
        every dataset except CINE SAX (1<->2) and CINE 4CH (4<->5).
        """
        inv: Dict[int, int] = {}
        for raw, net in self.raw_to_network.items():
            if net in inv and inv[net] != raw:
                raise ValueError(
                    f"{self.dataset}: network index {net} maps to multiple raw "
                    f"values ({inv[net]}, {raw}) — mapping is not invertible")
            inv[net] = raw
        return inv

    @property
    def is_submission_identity(self) -> bool:
        """True if network_to_raw is the identity (no remap needed for submission)."""
        return all(net == raw for net, raw in self.network_to_raw.items())

    @property
    def foreground_network_indices(self) -> List[int]:
        return [i for i in sorted(self.network_labels) if i != 0]

    def structures_json(self) -> Dict[str, str]:
        """network_index (as str) -> canonical name, for the on-disk structures.json."""
        return {str(idx): name for idx, name in sorted(self.network_labels.items())}


def get_label_map(cfg: Config, dataset: str) -> LabelMap:
    spec = cfg.datasets[dataset]
    return LabelMap(
        dataset=dataset,
        raw_to_canonical={int(k): v for k, v in spec["raw_to_canonical"].items()},
        network_labels={int(k): v for k, v in spec["network_labels"].items()},
    )


def remap_to_network(raw: np.ndarray, lm: LabelMap, strict: bool = True) -> np.ndarray:
    """
    Remap a raw annotation array to network indices using `lm`.

    Args:
        raw:    integer annotation array.
        lm:     the dataset's LabelMap.
        strict: if True, raise on a raw value not present in the mapping (other than
                values that are clearly background). SCAR-absent cases are fine because
                the SCAR raw value simply won't appear.
    Returns:
        np.ndarray (uint8) of network indices, same shape as `raw`.
    """
    raw = np.rint(raw).astype(np.int64)
    mapping = lm.raw_to_network
    present = set(int(u) for u in np.unique(raw))
    unknown = present - set(mapping)
    if unknown:
        msg = f"{lm.dataset}: raw labels {sorted(unknown)} not in mapping {mapping}"
        if strict:
            raise ValueError(msg)
        # non-strict: drop unknown labels to background
    out = np.zeros_like(raw, dtype=np.uint8)
    for raw_val, net_idx in mapping.items():
        if net_idx != 0:
            out[raw == raw_val] = net_idx
    return out


def remap_to_raw(net: np.ndarray, lm: LabelMap, strict: bool = True) -> np.ndarray:
    """
    Inverse of `remap_to_network`: map a network-index array back to the challenge's
    raw annotation integers — i.e. the SUBMISSION label convention. No-op for every
    dataset except CINE SAX (1<->2) and CINE 4CH (4<->5).

    Args:
        net:    integer network-index array (model/post-processing output).
        lm:     the dataset's LabelMap.
        strict: if True, raise on a network value not present in the mapping.
    Returns:
        np.ndarray (uint8) of raw labels, same shape as `net`.
    """
    net = np.rint(net).astype(np.int64)
    mapping = lm.network_to_raw
    present = set(int(u) for u in np.unique(net))
    unknown = present - set(mapping)
    if unknown:
        msg = f"{lm.dataset}: network labels {sorted(unknown)} not in mapping {mapping}"
        if strict:
            raise ValueError(msg)
        # non-strict: drop unknown labels to background
    out = np.zeros_like(net, dtype=np.uint8)
    for net_idx, raw_val in mapping.items():
        if raw_val != 0:
            out[net == net_idx] = raw_val
    return out


# ----------------------------------------------------------------------------
# Verification / diagnostics
# ----------------------------------------------------------------------------
def _ring_hole_score(ring_mask: np.ndarray, cavity_mask: np.ndarray) -> float:
    """Fraction of cavity voxels lying inside per-slice filled holes of the ring."""
    from scipy import ndimage
    if ring_mask.ndim == 4:
        ring_mask, cavity_mask = ring_mask[..., 0], cavity_mask[..., 0]
    slice_axis = int(np.argmin(ring_mask.shape))
    ring_s = np.moveaxis(ring_mask > 0, slice_axis, 0)
    cav = cavity_mask > 0
    holes = np.zeros_like(ring_s)
    for i in range(ring_s.shape[0]):
        holes[i] = ndimage.binary_fill_holes(ring_s[i]) & ~ring_s[i]
    holes = np.moveaxis(holes, 0, slice_axis)
    n = int(cav.sum())
    return float((holes & cav).sum()) / n if n else 0.0


def verify_labels(cfg: Config, dataset: str, n: int = 6) -> Dict:
    """
    Load up to `n` annotations for a dataset, report unique raw IDs and per-label
    voxel fractions, and ASSERT the raw label set is a subset of the configured
    mapping. For CINE SAX, additionally run a LOUD ring/hole swap check and assert
    that raw label 1 is the myocardium (ring) — the §4.1 swap.

    Returns a diagnostics dict; raises AssertionError on a violated expectation.
    """
    lm = get_label_map(cfg, dataset)
    spec = cfg.datasets[dataset]
    seq, view = spec["sequence"], spec["view"]
    anno_dir = cfg.anno_dir(seq, view)
    paths = sorted(anno_dir.glob("*.nii.gz"))[:n]
    if not paths:
        raise FileNotFoundError(f"no annotations under {anno_dir}")

    voxels: Dict[int, int] = {}
    expected_raw = set(lm.raw_to_canonical) | {0}
    for p in paths:
        lab = load_label(p).data
        for u in np.unique(lab):
            u = int(u)
            voxels[u] = voxels.get(u, 0) + int((lab == u).sum())
        unknown = set(int(u) for u in np.unique(lab)) - expected_raw
        assert not unknown, (
            f"{dataset}: {p.name} has unexpected raw labels {sorted(unknown)}; "
            f"expected subset of {sorted(expected_raw)}")

    total_fg = sum(v for k, v in voxels.items() if k != 0) or 1
    fractions = {k: voxels[k] / total_fg for k in sorted(voxels) if k != 0}

    result = {
        "dataset": dataset, "n_checked": len(paths),
        "raw_labels_seen": sorted(voxels), "fg_fractions": fractions,
        "raw_to_network": lm.raw_to_network,
    }

    # Loud SAX swap assertion (CINE SAX only).
    if dataset.endswith("CINE_SAX"):
        s1 = s2 = 0.0
        used = 0
        for p in paths:
            lab = load_label(p).data
            m1, m2 = (lab == 1), (lab == 2)
            if m1.sum() and m2.sum():
                s1 += _ring_hole_score(m1.astype(np.uint8), m2.astype(np.uint8))
                s2 += _ring_hole_score(m2.astype(np.uint8), m1.astype(np.uint8))
                used += 1
        s1, s2 = (s1 / used, s2 / used) if used else (0.0, 0.0)
        result["swap_check"] = {"score_label1_is_ring(MYO)": s1,
                                "score_label2_is_ring(MYO)": s2}
        assert s1 > s2, (
            f"CINE SAX SWAP CHECK FAILED: expected label 1 = MYO (ring), but "
            f"score(label1 ring)={s1:.3f} <= score(label2 ring)={s2:.3f}. "
            f"Re-examine config raw_to_canonical for {dataset}!")
        assert lm.raw_to_canonical.get(1) == "MYO", (
            f"CINE SAX config must map raw 1 -> MYO (swap), got "
            f"{lm.raw_to_canonical.get(1)}")
    return result


if __name__ == "__main__":
    from .config import load_config
    cfg = load_config()
    for ds in cfg.datasets:
        try:
            r = verify_labels(cfg, ds, n=4)
            extra = f"  swap={r['swap_check']}" if "swap_check" in r else ""
            print(f"[OK] {ds}: raw={r['raw_labels_seen']} "
                  f"frac={ {k: round(v,3) for k,v in r['fg_fractions'].items()} }"
                  f" -> net {r['raw_to_network']}{extra}")
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {ds}: {e}")
