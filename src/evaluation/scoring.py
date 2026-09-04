"""Challenge scoring: turn raw metrics into Task-1/Task-2/Overall scores.

Implements the CMR-MULTI *Ranking Methods* exactly:

Normalisation (all metrics -> [0, 1], higher-is-better)
    DSC, PCC, vPCC : used directly, clamped to >= 0  -> max(0, x)
    HD, ASD, RAE   : 1 / (1 + x)

Task 1 (Cine)
    Task1 = 0.7 * (0.4*DSC + 0.3/(1+HD) + 0.3/(1+ASD)) + 0.3 * max(0, PCC)

Task 2 (LGE)
    Task2 = 0.7 * DSC + 0.3 * (0.5*max(0, vPCC) + 0.5/(1+RAE))

Overall = (Task1 + Task2) / 2

This module is pure/aggregation only -- it never touches models or training, so
it is safe to edit while a training run is in progress. It consumes either
scalar aggregate metrics or a :class:`~src.evaluation.report.MetricsReport`
(for the segmentation terms) plus paired per-patient clinical values (for the
PCC / vPCC / RAE terms).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.data.registry import get_subproblem
from src.evaluation.report import MetricsReport

logger = logging.getLogger(__name__)


# --- Normalisation primitives ------------------------------------------------

def clamp_pos(x: float) -> float:
    """max(0, x) -- used for DSC / PCC / vPCC (already higher-is-better)."""
    return max(0.0, float(x))


def lower_is_better(x: float) -> float:
    """1 / (1 + x) -- maps a non-negative lower-is-better metric into (0, 1].

    Used for HD, ASD and RAE. ``x`` must be >= 0; NaN propagates as NaN so a
    missing metric is visible rather than silently scored as perfect.
    """
    x = float(x)
    if math.isnan(x):
        return float("nan")
    if x < 0:
        raise ValueError(f"lower_is_better expects x >= 0, got {x}")
    return 1.0 / (1.0 + x)


# --- Clinical correlation / error helpers ------------------------------------

def pearson(pred: Sequence[float], gt: Sequence[float]) -> float:
    """Pearson correlation between paired predicted and ground-truth values.

    Pairs where either side is NaN are dropped. Returns 0.0 (the neutral,
    post-clamp value) when fewer than two valid pairs remain or either side has
    zero variance -- correlation is undefined there, and the challenge clamps
    the clinical term to >= 0 anyway.
    """
    p = np.asarray(pred, dtype=float)
    g = np.asarray(gt, dtype=float)
    if p.shape != g.shape:
        raise ValueError(f"pearson: shape mismatch {p.shape} vs {g.shape}")
    mask = ~(np.isnan(p) | np.isnan(g))
    p, g = p[mask], g[mask]
    if p.size < 2 or np.std(p) == 0 or np.std(g) == 0:
        logger.warning("pearson: undefined (n=%d, std_pred=%.3g, std_gt=%.3g) -> 0.0",
                       p.size, float(np.std(p)) if p.size else 0.0,
                       float(np.std(g)) if g.size else 0.0)
        return 0.0
    return float(np.corrcoef(p, g)[0, 1])


def relative_absolute_error(pred: Sequence[float], gt: Sequence[float]) -> float:
    """Mean of |pred - gt| / |gt| over patients with non-zero ground truth.

    Patients with zero ground-truth scar mass are excluded (per the challenge
    definition), as are NaN pairs. Returns NaN if no valid patient remains.
    """
    p = np.asarray(pred, dtype=float)
    g = np.asarray(gt, dtype=float)
    if p.shape != g.shape:
        raise ValueError(f"RAE: shape mismatch {p.shape} vs {g.shape}")
    mask = ~(np.isnan(p) | np.isnan(g)) & (g != 0)
    p, g = p[mask], g[mask]
    if p.size == 0:
        logger.warning("RAE: no patients with non-zero ground-truth mass -> NaN")
        return float("nan")
    return float(np.mean(np.abs(p - g) / np.abs(g)))


# --- Score container ---------------------------------------------------------

@dataclass(frozen=True)
class ChallengeScore:
    """All inputs and computed sub-scores for one submission.

    Segmentation terms are means across all structures/views/patients of the
    task. Clinical terms are the aggregate correlations/error across patients.
    ``ef_pcc`` / ``mass_vpcc`` / ``mass_rae`` may be None when clinical inputs
    were not supplied; the corresponding score is then reported as partial.
    """

    # Task 1 (Cine) segmentation
    task1_dsc: float
    task1_hd: float
    task1_asd: float
    # Task 1 clinical
    ef_pcc: float | None
    # Task 2 (LGE) segmentation
    task2_dsc: float
    # Task 2 clinical
    mass_vpcc: float | None
    mass_rae: float | None

    # -- component scores -----------------------------------------------------
    @property
    def task1_seg(self) -> float:
        """Segmentation component of Task 1 (0.4:0.3:0.3 over DSC:HD:ASD)."""
        return (0.4 * clamp_pos(self.task1_dsc)
                + 0.3 * lower_is_better(self.task1_hd)
                + 0.3 * lower_is_better(self.task1_asd))

    @property
    def task1(self) -> float:
        """Full Task-1 score. Requires ``ef_pcc``."""
        if self.ef_pcc is None:
            raise ValueError("task1 needs ef_pcc; use task1_partial for seg-only.")
        return 0.7 * self.task1_seg + 0.3 * clamp_pos(self.ef_pcc)

    @property
    def task1_partial(self) -> float:
        """Task-1 assuming a perfect clinical term (upper bound when EF absent)."""
        return 0.7 * self.task1_seg + 0.3 * 1.0

    @property
    def task2_clinical(self) -> float:
        """Clinical component of Task 2 (0.5:0.5 over vPCC:RAE). Requires both."""
        if self.mass_vpcc is None or self.mass_rae is None:
            raise ValueError("task2_clinical needs mass_vpcc and mass_rae.")
        return 0.5 * clamp_pos(self.mass_vpcc) + 0.5 * lower_is_better(self.mass_rae)

    @property
    def task2(self) -> float:
        """Full Task-2 score. Requires ``mass_vpcc`` and ``mass_rae``."""
        return 0.7 * clamp_pos(self.task2_dsc) + 0.3 * self.task2_clinical

    @property
    def task2_partial(self) -> float:
        """Task-2 assuming a perfect clinical term (upper bound when mass absent)."""
        return 0.7 * clamp_pos(self.task2_dsc) + 0.3 * 1.0

    @property
    def is_complete(self) -> bool:
        """True when every clinical term is available for an exact Overall."""
        return (self.ef_pcc is not None
                and self.mass_vpcc is not None
                and self.mass_rae is not None)

    @property
    def overall(self) -> float:
        """Overall = (Task1 + Task2) / 2. Requires all clinical terms."""
        return (self.task1 + self.task2) / 2.0

    # -- reporting ------------------------------------------------------------
    def format_table(self) -> str:
        """Human-readable breakdown, mirroring the leaderboard columns."""
        def s(x: float | None) -> str:
            return "  n/a" if x is None else f"{x:6.4f}"
        lines = [
            "Challenge score breakdown",
            "-" * 46,
            f"  Task 1 (Cine)   DSC        {s(self.task1_dsc)}",
            f"                  HD (mm)    {s(self.task1_hd)}",
            f"                  ASD (mm)   {s(self.task1_asd)}",
            f"                  EF PCC     {s(self.ef_pcc)}",
            f"                  Task 1     {s(self.task1) if self.ef_pcc is not None else s(None)}"
            + ("" if self.ef_pcc is not None
               else f"   (seg-only upper bound {self.task1_partial:6.4f})"),
            "-" * 46,
            f"  Task 2 (LGE)    DSC        {s(self.task2_dsc)}",
            f"                  Mass vPCC  {s(self.mass_vpcc)}",
            f"                  Mass RAE   {s(self.mass_rae)}",
            f"                  Task 2     {s(self.task2) if (self.mass_vpcc is not None and self.mass_rae is not None) else s(None)}"
            + ("" if (self.mass_vpcc is not None and self.mass_rae is not None)
               else f"   (seg-only upper bound {self.task2_partial:6.4f})"),
            "-" * 46,
        ]
        if self.is_complete:
            lines.append(f"  OVERALL                    {self.overall:6.4f}")
        else:
            lines.append("  OVERALL                      n/a   "
                         "(supply clinical inputs for an exact score)")
            lines.append(f"  seg-only upper bound       "
                         f"{(self.task1_partial + self.task2_partial) / 2:6.4f}")
        return "\n".join(lines)

    def as_dict(self) -> dict[str, float | None]:
        d: dict[str, float | None] = {
            "task1_dsc": self.task1_dsc,
            "task1_hd": self.task1_hd,
            "task1_asd": self.task1_asd,
            "ef_pcc": self.ef_pcc,
            "task2_dsc": self.task2_dsc,
            "mass_vpcc": self.mass_vpcc,
            "mass_rae": self.mass_rae,
            "task1": self.task1 if self.ef_pcc is not None else None,
            "task2": (self.task2
                      if (self.mass_vpcc is not None and self.mass_rae is not None)
                      else None),
            "overall": self.overall if self.is_complete else None,
        }
        return d


# --- Aggregation from a MetricsReport ----------------------------------------

def _task_segmentation_means(report: MetricsReport) -> dict[int, dict[str, float]]:
    """Pool per-case Dice/HD95/ASSD by challenge task (1 or 2).

    The challenge averages each metric "across all structures, views, and
    patients", so this is a flat mean over every per-case value collected for
    the task's sub-problems -- structures with more cases carry more weight,
    matching a per-(structure x view x patient) average.
    """
    pooled: dict[int, dict[str, list[float]]] = {
        1: {"dice": [], "hd95": [], "assd": []},
        2: {"dice": [], "hd95": [], "assd": []},
    }
    for (sub_problem, _structure, metric), vals in report._values.items():
        try:
            task = get_subproblem(sub_problem).task
        except KeyError:
            logger.warning("scoring: unknown sub-problem '%s' skipped", sub_problem)
            continue
        if metric in pooled[task]:
            pooled[task][metric].extend(vals)

    out: dict[int, dict[str, float]] = {}
    for task, metrics in pooled.items():
        out[task] = {
            m: (float(np.mean(v)) if v else float("nan"))
            for m, v in metrics.items()
        }
    return out


def score_from_report(
    report: MetricsReport,
    *,
    ef_pred: Sequence[float] | None = None,
    ef_gt: Sequence[float] | None = None,
    mass_pred: Sequence[float] | None = None,
    mass_gt: Sequence[float] | None = None,
) -> ChallengeScore:
    """Build a :class:`ChallengeScore` from a segmentation report + clinical pairs.

    Segmentation terms come from ``report``. Clinical terms are computed from the
    paired per-patient arrays when supplied; omit a pair to leave that term None
    (the Overall is then reported as a seg-only upper bound).
    """
    seg = _task_segmentation_means(report)

    ef_pcc = None
    if ef_pred is not None and ef_gt is not None:
        ef_pcc = pearson(ef_pred, ef_gt)

    mass_vpcc = mass_rae = None
    if mass_pred is not None and mass_gt is not None:
        mass_vpcc = pearson(mass_pred, mass_gt)
        mass_rae = relative_absolute_error(mass_pred, mass_gt)

    return ChallengeScore(
        task1_dsc=seg[1]["dice"],
        task1_hd=seg[1]["hd95"],
        task1_asd=seg[1]["assd"],
        ef_pcc=ef_pcc,
        task2_dsc=seg[2]["dice"],
        mass_vpcc=mass_vpcc,
        mass_rae=mass_rae,
    )
