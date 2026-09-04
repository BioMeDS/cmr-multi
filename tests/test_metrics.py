# ============================================================================
# tests/test_metrics.py
#
# Unit tests for the official metrics (spec §8.5) and the label-harmonization
# swap. Run with: .venv/bin/python -m pytest tests/ -q
# ============================================================================
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.metrics import (                                     # noqa: E402
    dice, structure_metrics, directed_surface_distances, hausdorff, asd,
    volume_ml, pearson_cc, relative_absolute_error)


# ---- DSC --------------------------------------------------------------------
def test_dice_identical_and_disjoint():
    a = np.zeros((10, 10), bool); a[2:6, 2:6] = True
    assert dice(a, a) == 1.0
    b = np.zeros((10, 10), bool); b[7:9, 7:9] = True
    assert dice(a, b) == 0.0


def test_dice_two_empty_is_perfect():
    z = np.zeros((8, 8), bool)
    assert dice(z, z) == 1.0


# ---- HD / ASD ---------------------------------------------------------------
def test_hd_asd_zero_for_identical():
    m = np.zeros((20, 20), bool); m[5:15, 5:15] = True
    sm = structure_metrics(m, m, spacing=(1.0, 1.0))
    assert sm.hd == 0.0 and sm.asd == 0.0


def test_hd_ge_asd_always():
    rng = np.random.RandomState(0)
    for _ in range(5):
        p = np.zeros((30, 30), bool); g = np.zeros((30, 30), bool)
        p[5:20, 5:20] = True
        g[7:22, 6:21] = True
        sm = structure_metrics(p, g, spacing=(1.3, 0.8))
        assert sm.hd >= sm.asd - 1e-9


def test_spacing_scaling_doubles_hd_and_asd():
    p = np.zeros((40, 40), bool); p[10:25, 10:25] = True
    g = np.zeros((40, 40), bool); g[12:27, 11:26] = True
    d1 = directed_surface_distances(p, g, (1.0, 1.0))
    d2 = directed_surface_distances(p, g, (2.0, 2.0))
    assert hausdorff(*d2) == pytest.approx(2 * hausdorff(*d1), rel=1e-6)
    assert asd(*d2) == pytest.approx(2 * asd(*d1), rel=1e-6)


def test_absence_rules():
    p = np.zeros((10, 10), bool)
    g = np.zeros((10, 10), bool); g[2:5, 2:5] = True
    # GT present, pred empty (FN) -> DSC 0, HD/ASD penalty
    sm = structure_metrics(p, g, (1.0, 1.0), hd_penalty_mm=373.0)
    assert sm.dice == 0.0 and sm.hd == 373.0 and sm.asd == 373.0
    # both empty -> perfect
    sm2 = structure_metrics(p, p, (1.0, 1.0))
    assert sm2.dice == 1.0 and sm2.hd == 0.0


# ---- Physical volume --------------------------------------------------------
def test_physical_volume_cube():
    # 10x10x10 voxels at 1mm spacing = 1000 mm^3 = 1.0 mL
    cube = np.zeros((12, 12, 12), bool); cube[1:11, 1:11, 1:11] = True
    assert volume_ml(cube, (1.0, 1.0, 1.0)) == pytest.approx(1.0)
    # doubling z spacing doubles the volume
    assert volume_ml(cube, (1.0, 1.0, 2.0)) == pytest.approx(2.0)


# ---- PCC / RAE --------------------------------------------------------------
def test_pearson_perfect_and_noise():
    gt = np.arange(20, dtype=float)
    assert pearson_cc(2 * gt + 3, gt) == pytest.approx(1.0)
    rng = np.random.RandomState(1)
    r = pearson_cc(rng.randn(200), rng.randn(200))
    assert abs(r) < 0.3


def test_rae_perfect_and_excludes_zero_gt():
    gt = np.array([10.0, 0.0, 5.0, 0.0])
    pred = gt.copy()
    assert relative_absolute_error(pred, gt) == pytest.approx(0.0)
    # zero-GT patients excluded; a wrong pred there must not affect RAE
    pred2 = np.array([10.0, 99.0, 5.0, 42.0])
    assert relative_absolute_error(pred2, gt) == pytest.approx(0.0)
    # known error on a nonzero-GT patient
    pred3 = np.array([12.0, 0.0, 5.0, 0.0])     # 20% off on first
    assert relative_absolute_error(pred3, gt) == pytest.approx(0.1)  # mean(0.2, 0)/2
