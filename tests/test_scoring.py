"""Tests for challenge scoring -- validated against the published leaderboard.

Run standalone (no pytest needed):
    python tests/test_scoring.py
or with pytest:
    pytest tests/test_scoring.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.scoring import (  # noqa: E402
    ChallengeScore,
    clamp_pos,
    lower_is_better,
    pearson,
    relative_absolute_error,
    score_from_report,
)
from src.evaluation.report import MetricsReport  # noqa: E402


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def test_normalisation_primitives() -> None:
    assert clamp_pos(-0.4) == 0.0
    assert clamp_pos(0.9) == 0.9
    assert _close(lower_is_better(0.0), 1.0)
    assert _close(lower_is_better(2.72), 1.0 / 3.72)
    assert math.isnan(lower_is_better(float("nan")))


def test_pearson_and_rae() -> None:
    assert _close(pearson([1, 2, 3], [2, 4, 6]), 1.0)
    assert _close(pearson([1, 2, 3], [6, 4, 2]), -1.0)
    # undefined -> neutral 0.0
    assert pearson([1.0], [1.0]) == 0.0
    assert pearson([1, 1, 1], [1, 2, 3]) == 0.0
    # RAE excludes zero-GT patients
    assert _close(relative_absolute_error([2, 0], [1, 0]), 1.0)  # only first counts
    assert _close(relative_absolute_error([1, 1], [1, 1]), 0.0)


def test_leaderboard_top_team_reproduced() -> None:
    """Top team: DSC 0.99, HD 2.72, ASD 0.03, EF 1.0 / DSC 0.97, vPCC 1.0, RAE 0.0
    -> Task1 0.84, Task2 0.98, Overall 0.91 (as displayed, 2 d.p.)."""
    s = ChallengeScore(
        task1_dsc=0.99, task1_hd=2.72, task1_asd=0.03, ef_pcc=1.0,
        task2_dsc=0.97, mass_vpcc=1.0, mass_rae=0.0,
    )
    assert _close(round(s.task1, 2), 0.84)
    assert _close(round(s.task2, 2), 0.98)
    assert _close(round(s.overall, 2), 0.91)
    # exact values for regression safety
    assert _close(s.task1, 0.7 * (0.4 * 0.99 + 0.3 / 3.72 + 0.3 / 1.03) + 0.3)
    assert _close(s.task2, 0.7 * 0.97 + 0.3 * (0.5 + 0.5))
    assert s.is_complete


def test_clamping_of_negative_clinical() -> None:
    s = ChallengeScore(
        task1_dsc=0.9, task1_hd=1.0, task1_asd=1.0, ef_pcc=-0.5,
        task2_dsc=0.9, mass_vpcc=-0.3, mass_rae=0.2,
    )
    # negative PCC contributes 0, not a negative amount
    assert _close(s.task1, 0.7 * (0.4 * 0.9 + 0.3 * 0.5 + 0.3 * 0.5) + 0.0)
    assert _close(s.task2, 0.7 * 0.9 + 0.3 * (0.0 + 0.5 / 1.2))


def test_partial_scores_when_clinical_missing() -> None:
    s = ChallengeScore(
        task1_dsc=0.9, task1_hd=1.0, task1_asd=1.0, ef_pcc=None,
        task2_dsc=0.9, mass_vpcc=None, mass_rae=None,
    )
    assert not s.is_complete
    # upper bound assumes a perfect clinical term
    assert _close(s.task1_partial, 0.7 * (0.4 * 0.9 + 0.3 * 0.5 + 0.3 * 0.5) + 0.3)
    assert _close(s.task2_partial, 0.7 * 0.9 + 0.3)
    # formatting must not raise when terms are missing
    assert "n/a" in s.format_table()


def test_score_from_report_pools_by_task() -> None:
    report = MetricsReport()
    # cine_sax -> task 1
    report.add_case("cine_sax", {
        "lv_myo": {"dice": 0.90, "hd95": 3.0, "assd": 0.5},
        "lv_cavity": {"dice": 0.94, "hd95": 2.0, "assd": 0.4},
    })
    # lge_sax -> task 2
    report.add_case("lge_sax", {
        "scar": {"dice": 0.50, "hd95": 6.0, "assd": 1.0},
        "lv_myo": {"dice": 0.80, "hd95": 3.0, "assd": 0.6},
    })
    s = score_from_report(
        report,
        ef_pred=[60, 40, 55], ef_gt=[58, 42, 54],
        mass_pred=[10, 5, 0], mass_gt=[9, 6, 0],
    )
    assert _close(s.task1_dsc, (0.90 + 0.94) / 2)
    assert _close(s.task2_dsc, (0.50 + 0.80) / 2)
    assert s.ef_pcc is not None and s.mass_vpcc is not None and s.mass_rae is not None
    assert s.is_complete
    assert 0.0 <= s.overall <= 1.0


def _run_all() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\n{len(tests)} test(s) passed.")


if __name__ == "__main__":
    _run_all()
