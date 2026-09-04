"""Aggregate per-case metrics into a structured report (CSV + console table)."""
from __future__ import annotations

import csv
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MetricsReport:
    """Collect per-case/structure metrics and emit aggregate summaries.

    Records are stored as ``(sub_problem, structure, metric_name) -> [values]``.
    """

    _values: dict[tuple[str, str, str], list[float]]

    def __init__(self) -> None:
        self._values = defaultdict(list)

    def add_case(self, sub_problem: str, case_metrics: dict[str, dict[str, float]]) -> None:
        """Add one case's metrics (output of ``metrics.evaluate_case``)."""
        for structure, metrics in case_metrics.items():
            for metric_name, value in metrics.items():
                if value is not None and not (isinstance(value, float) and math.isnan(value)):
                    self._values[(sub_problem, structure, metric_name)].append(float(value))

    def _aggregate(self) -> list[dict[str, object]]:
        rows: dict[tuple[str, str], dict[str, object]] = {}
        for (sp, structure, metric), vals in self._values.items():
            key = (sp, structure)
            row = rows.setdefault(key, {"sub_problem": sp, "structure": structure})
            arr = np.array(vals)
            row[f"mean_{metric}"] = round(float(arr.mean()), 4)
            row[f"std_{metric}"] = round(float(arr.std()), 4)
            row["n"] = len(vals)
        return list(rows.values())

    def to_csv(self, path: Path) -> Path:
        """Write the aggregated report to CSV."""
        rows = self._aggregate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = ["sub_problem", "structure", "n",
                  "mean_dice", "std_dice", "mean_hd95", "std_hd95", "mean_assd", "std_assd"]
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for row in sorted(rows, key=lambda r: (r["sub_problem"], r["structure"])):
                writer.writerow({k: row.get(k, "") for k in fields})
        logger.info("Wrote metrics report -> %s", path)
        return path

    def print_table(self) -> None:
        """Print a formatted aggregate table to stdout."""
        rows = sorted(self._aggregate(), key=lambda r: (r["sub_problem"], r["structure"]))
        if not rows:
            print("No metrics collected.")
            return
        header = f"{'sub_problem':<12} {'structure':<12} {'n':>4} " \
                 f"{'Dice':>14} {'HD95':>14} {'ASSD':>14}"
        print(header)
        print("-" * len(header))
        for r in rows:
            dice = f"{r.get('mean_dice', float('nan')):.3f}±{r.get('std_dice', 0):.3f}"
            hd95 = f"{r.get('mean_hd95', float('nan')):.2f}±{r.get('std_hd95', 0):.2f}"
            assd = f"{r.get('mean_assd', float('nan')):.2f}±{r.get('std_assd', 0):.2f}"
            print(f"{r['sub_problem']:<12} {r['structure']:<12} {r['n']:>4} "
                  f"{dice:>14} {hd95:>14} {assd:>14}")
