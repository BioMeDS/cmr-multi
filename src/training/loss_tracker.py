"""Parse nnU-Net training logs into per-epoch loss/Dice CSVs and plots.

Supports two log dialects:

* MedNeXt / nnU-Net v1 multi-line block (actual runtime format)::

      epoch:  0
      2026-...: train loss : -0.4664
      2026-...: validation loss: -0.5512
      2026-...: Average global foreground Dice: [0.80, 0.90, 0.66]

* nnU-Net v2 / doc single-line fallback::

      Epoch 42: train loss 0.1234, val loss 0.5678
      Pseudo dice [0.91, 0.84]
"""
from __future__ import annotations

import csv
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_RE_EPOCH = re.compile(r"epoch[:\s]+(\d+)\b", re.IGNORECASE)
_RE_TRAIN = re.compile(r"train[_ ]loss[:\s]+(-?\d+\.?\d*)", re.IGNORECASE)
_RE_VAL = re.compile(r"val(?:idation)?[_ ]loss[:\s]+(-?\d+\.?\d*)", re.IGNORECASE)
_RE_DICE = re.compile(r"(?:Mean Validation Dice|pseudo dice mean)[:\s]+(-?\d+\.?\d*)", re.IGNORECASE)
_RE_DICE_LIST = re.compile(r"(?:pseudo dice|foreground dice)[:\s]+\[([^\]]*)\]", re.IGNORECASE)


@dataclass
class EpochRecord:
    """Metrics for one training epoch."""

    epoch: int
    train_loss: float | None = None
    val_loss: float | None = None
    val_dice: float | None = None


class LossTracker:
    """Accumulate per-epoch metrics, persist to CSV, plot, and detect overfit."""

    def __init__(self, subproblem: str, fold: int, logs_dir: Path) -> None:
        self.subproblem = subproblem
        self.fold = fold
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.records: list[EpochRecord] = []
        self._current: EpochRecord | None = None

    @property
    def csv_path(self) -> Path:
        return self.logs_dir / f"{self.subproblem}_fold{self.fold}_losses.csv"

    @property
    def plot_path(self) -> Path:
        return self.logs_dir / f"{self.subproblem}_fold{self.fold}_losses.png"

    # --- streaming parse ----------------------------------------------------
    def feed_line(self, line: str) -> None:
        """Feed one log line; flushes the previous epoch when a new one starts."""
        m = _RE_EPOCH.search(line)
        if m:
            self._flush()
            self._current = EpochRecord(epoch=int(m.group(1)))
            # single-line form may carry losses on the same line
            self._scan(line)
            return
        if self._current is not None:
            self._scan(line)

    def _scan(self, line: str) -> None:
        assert self._current is not None
        if (t := _RE_TRAIN.search(line)):
            self._current.train_loss = float(t.group(1))
        if (v := _RE_VAL.search(line)):
            self._current.val_loss = float(v.group(1))
        if (d := _RE_DICE.search(line)):
            self._current.val_dice = float(d.group(1))
        elif (dl := _RE_DICE_LIST.search(line)) and self._current.val_dice is None:
            parts = [p for p in re.split(r"[,\s]+", dl.group(1).strip()) if p]
            vals = [float(p) for p in parts if _is_float(p)]
            if vals:
                self._current.val_dice = sum(vals) / len(vals)

    def _flush(self) -> None:
        if self._current is not None:
            self.records.append(self._current)
            self._current = None

    def parse_file(self, log_file: Path) -> None:
        """Parse an entire nnU-Net training log file."""
        with Path(log_file).open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                self.feed_line(line)
        self._flush()

    # --- outputs ------------------------------------------------------------
    def save_csv(self) -> Path:
        """Write accumulated records to CSV."""
        self._flush()
        with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["epoch", "train_loss", "val_loss", "val_dice"])
            writer.writeheader()
            for rec in self.records:
                writer.writerow(asdict(rec))
        logger.info("[%s f%d] wrote %d epochs -> %s",
                    self.subproblem, self.fold, len(self.records), self.csv_path)
        return self.csv_path

    def plot(self) -> Path | None:
        """Plot train/val loss (and Dice) curves to PNG."""
        self._flush()
        if not self.records:
            return None
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib unavailable; skipping plot.")
            return None

        epochs = [r.epoch for r in self.records]
        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax1.plot(epochs, [r.train_loss for r in self.records], "b-", label="train loss")
        ax1.plot(epochs, [r.val_loss for r in self.records], "r-", label="val loss")
        ax1.set_xlabel("epoch"); ax1.set_ylabel("loss"); ax1.legend(loc="upper right")
        if any(r.val_dice is not None for r in self.records):
            ax2 = ax1.twinx()
            ax2.plot(epochs, [r.val_dice for r in self.records], "g--", label="val dice")
            ax2.set_ylabel("val dice"); ax2.legend(loc="lower right")
        ax1.set_title(f"{self.subproblem} fold {self.fold}")
        fig.tight_layout(); fig.savefig(self.plot_path, dpi=120); plt.close(fig)
        return self.plot_path

    def best_val_dice(self) -> float | None:
        vals = [r.val_dice for r in self.records if r.val_dice is not None]
        return max(vals) if vals else None

    def detect_overfitting(self, patience: int = 50) -> bool:
        """Flag overfitting if val_loss rose for ``patience`` consecutive epochs."""
        vals = [r.val_loss for r in self.records if r.val_loss is not None]
        if len(vals) <= patience:
            return False
        streak = 0
        for prev, cur in zip(vals, vals[1:]):
            streak = streak + 1 if cur > prev else 0
            if streak >= patience:
                return True
        return False


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False
