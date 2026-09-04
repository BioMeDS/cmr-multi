# ============================================================================
# tests/test_harmonization.py
#
# Unit tests for label harmonization — especially the CINE-SAX MYO/LV SWAP
# (raw 1=MYO, 2=LV, 3=RV -> network 1=LV, 2=MYO, 3=RV) and the RAS->LA mapping.
# These run on config.yaml only (no NIfTI data needed).
# ============================================================================
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config                              # noqa: E402
from common.label_harmonization import (                            # noqa: E402
    get_label_map, remap_to_network, remap_to_raw)


def test_cine_sax_swap_mapping():
    cfg = load_config()
    lm = get_label_map(cfg, "Dataset011_CINE_SAX")
    # raw 1=MYO -> net 2 ; raw 2=LV -> net 1 ; raw 3=RV -> net 3  (the swap fix)
    assert lm.raw_to_network == {0: 0, 1: 2, 2: 1, 3: 3}
    raw = np.array([[0, 1, 2, 3]], dtype=np.int16)
    net = remap_to_network(raw, lm)
    assert net.tolist() == [[0, 2, 1, 3]]


def test_ras_is_left_atrium():
    cfg = load_config()
    lm = get_label_map(cfg, "Dataset024_LGE_RAS")
    assert lm.network_labels[1] == "LA"          # NOT RA (LASC2018 source)
    assert lm.raw_to_network == {0: 0, 1: 1}


def test_lge_sax_not_swapped():
    cfg = load_config()
    lm = get_label_map(cfg, "Dataset021_LGE_SAX")
    # raw 1=LV, 2=MYO, 3=SCAR, 4=RV -> identity (no swap)
    assert lm.raw_to_network == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}


def test_scar_absent_is_valid():
    cfg = load_config()
    lm = get_label_map(cfg, "Dataset021_LGE_SAX")
    raw = np.array([0, 1, 2, 4], dtype=np.int16)   # no SCAR (label 3) present
    net = remap_to_network(raw, lm, strict=True)   # must not raise
    assert set(net.tolist()) == {0, 1, 2, 4}


# ----------------------------------------------------------------------------
# Submission relabeling (network -> raw), used by docker/predict_entry.py
# ----------------------------------------------------------------------------
def test_cine_sax_submission_relabel():
    """Spec: CINE SAX must write 1=LV_Myo, 2=LV_Cavity, 3=RV_Cavity."""
    cfg = load_config()
    lm = get_label_map(cfg, "Dataset011_CINE_SAX")
    # network 1=LV -> raw 2 ; network 2=MYO -> raw 1 ; network 3=RV -> raw 3
    assert lm.network_to_raw == {0: 0, 1: 2, 2: 1, 3: 3}
    assert not lm.is_submission_identity
    net = np.array([[0, 1, 2, 3]], dtype=np.int16)         # bg, LV, MYO, RV
    sub = remap_to_raw(net, lm)
    assert sub.tolist() == [[0, 2, 1, 3]]                  # -> bg, 2, 1, 3
    # The contract: submission label 1 is the myocardium (the SAX swap).
    assert lm.raw_to_canonical[1] == "MYO"


def test_cine_4ch_submission_relabel():
    """Spec: CINE 4CH must write 4=RA, 5=LA (network has 4=LA, 5=RA)."""
    cfg = load_config()
    lm = get_label_map(cfg, "Dataset013_CINE_4CH")
    assert lm.network_to_raw == {0: 0, 1: 1, 2: 2, 3: 3, 4: 5, 5: 4}
    assert not lm.is_submission_identity
    net = np.array([0, 1, 2, 3, 4, 5], dtype=np.int16)     # ..., LA=4, RA=5
    sub = remap_to_raw(net, lm)
    assert sub.tolist() == [0, 1, 2, 3, 5, 4]              # LA->5, RA->4


def test_lge_views_submission_identity():
    """LGE views and CINE 2CH already match the submission convention (no-op)."""
    cfg = load_config()
    for ds in ("Dataset012_CINE_2CH", "Dataset021_LGE_SAX",
               "Dataset022_LGE_2CH", "Dataset023_LGE_4CH", "Dataset024_LGE_RAS"):
        lm = get_label_map(cfg, ds)
        assert lm.is_submission_identity, ds


def test_remap_to_raw_inverts_remap_to_network():
    """raw -> network -> raw is a round-trip for every dataset."""
    cfg = load_config()
    for ds in cfg.datasets:
        lm = get_label_map(cfg, ds)
        raw_vals = np.array(sorted(lm.raw_to_network), dtype=np.int16)
        assert remap_to_raw(remap_to_network(raw_vals, lm), lm).tolist() == raw_vals.tolist(), ds
