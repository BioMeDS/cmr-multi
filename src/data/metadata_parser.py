"""Parse the CMR-MULTI ``.xlsx`` workbooks into typed case records.

The challenge ships one workbook per sequence whose *sheets* are the views.
Columns vary: the CINE workbook uses ``patient_id`` while the LGE workbook uses
the Chinese header ``编号`` ("number"). Clinical columns are optional and only
present on SAX sheets (``LVEF`` for CINE, ``Scar_Quality`` for LGE). LVEF is
stored as a percentage string such as ``"31.73%"``.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import Config
from src.data.registry import SubProblem

logger = logging.getLogger(__name__)

# Candidate header names for the case id column, in priority order.
_ID_COLUMNS = ("patient_id", "编号", "case_id", "id", "ID")


@dataclass(frozen=True)
class CaseRecord:
    """One annotated case for a sub-problem.

    Attributes:
        case_id: Zero-padded identifier derived from the source (e.g. ``"001"``).
        image_path: Absolute path to the image NIfTI.
        anno_path: Absolute path to the annotation NIfTI.
        clinical_value: Parsed clinical metric (LVEF fraction or scar quality)
            when present, else None.
    """

    case_id: str
    image_path: Path
    anno_path: Path
    clinical_value: float | None = None

    @property
    def has_annotation(self) -> bool:
        return self.anno_path.exists()


def _parse_clinical(value: object) -> float | None:
    """Parse a clinical cell into a float; handles percent strings and NaN."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("%"):
        try:
            return float(text[:-1]) / 100.0  # store LVEF as a fraction
        except ValueError:
            return None
    try:
        return float(text)
    except ValueError:
        return None


def _find_id_column(columns: list[str]) -> str | None:
    for cand in _ID_COLUMNS:
        if cand in columns:
            return cand
    return None


def _normalise_case_id(raw: object, fallback_index: int) -> str:
    """Produce a stable zero-padded case id from a sheet cell."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return f"{fallback_index + 1:03d}"
    if isinstance(raw, float) and raw.is_integer():
        raw = int(raw)
    text = str(raw).strip()
    if text.isdigit():
        return f"{int(text):03d}"
    # Otherwise derive digits from a path-like or arbitrary string.
    digits = re.findall(r"\d+", text)
    return f"{int(digits[-1]):03d}" if digits else text


def parse_subproblem(cfg: Config, sp: SubProblem) -> list[CaseRecord]:
    """Parse all case records for a sub-problem from its workbook sheet.

    Image/annotation paths in the workbook are relative to ``data_root``; we
    resolve them and fall back to the on-disk ``image/`` and ``anno/`` folders
    when the workbook is missing or a path does not resolve.

    Args:
        cfg: Loaded configuration.
        sp: Sub-problem definition.

    Returns:
        A list of :class:`CaseRecord`, one per row with a resolvable image.
    """
    workbook = cfg.metadata_path(sp.metadata_workbook_key)
    data_root = cfg.paths.data_root

    if not workbook.exists():
        logger.warning("Workbook missing (%s); scanning folders instead.", workbook)
        return _scan_folder(cfg, sp)

    try:
        df = pd.read_excel(workbook, sheet_name=sp.metadata_sheet)
    except Exception as exc:  # sheet missing / unreadable
        logger.warning("Could not read sheet '%s' from %s: %s", sp.metadata_sheet, workbook, exc)
        return _scan_folder(cfg, sp)

    columns = list(df.columns)
    id_col = _find_id_column(columns)
    clinical_col = sp.clinical_column if sp.clinical_column in columns else None

    records: list[CaseRecord] = []
    for idx, row in df.iterrows():
        img_rel = row.get("image_path")
        anno_rel = row.get("anno_path")
        if not isinstance(img_rel, str) or not isinstance(anno_rel, str):
            logger.warning("[%s] row %s missing image/anno path; skipping.", sp.name, idx)
            continue
        image_path = (data_root / img_rel).resolve()
        anno_path = (data_root / anno_rel).resolve()
        if not image_path.exists():
            logger.warning("[%s] image not found: %s; skipping.", sp.name, image_path)
            continue
        case_id = _normalise_case_id(row.get(id_col) if id_col else None, int(idx))
        clinical = _parse_clinical(row.get(clinical_col)) if clinical_col else None
        records.append(CaseRecord(case_id, image_path, anno_path, clinical))

    logger.info("[%s] parsed %d records from %s:%s", sp.name, len(records), workbook.name, sp.metadata_sheet)
    return records


def _scan_folder(cfg: Config, sp: SubProblem) -> list[CaseRecord]:
    """Fallback: pair image/anno files by name under the sub-problem folder."""
    base = cfg.paths.data_root / sp.relative_path
    image_dir, anno_dir = base / "image", base / "anno"
    records: list[CaseRecord] = []
    if not image_dir.is_dir():
        logger.warning("[%s] image dir not found: %s", sp.name, image_dir)
        return records
    for i, img in enumerate(sorted(image_dir.glob("*.nii.gz"))):
        anno = anno_dir / img.name
        case_id = _normalise_case_id(img.stem.replace(".nii", ""), i)
        records.append(CaseRecord(case_id, img.resolve(), anno.resolve()))
    logger.info("[%s] scanned %d image files from %s", sp.name, len(records), image_dir)
    return records
