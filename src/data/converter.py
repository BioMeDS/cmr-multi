"""Convert the CMR-MULTI folder structure into nnU-Net v2 raw format.

Output layout per sub-problem (nnU-Net **v1**)::

    <nnunet_raw_data_base>/nnUNet_raw_data/Task{id}_{name}/
    ├── dataset.json                       # v1 schema (modality / labels / training)
    ├── imagesTr/{name}_{case}_{tp}_0000.nii.gz
    └── labelsTr/{name}_{case}_{tp}.nii.gz

CINE caveat
-----------
CINE volumes are stored 3D as ``(X, Y, slices*timepoints)`` — the data is NOT a
literal 4D NIfTI. ``sax_slice_info.json`` records the number of timepoints per
SAX case so the axis can be un-flattened. Two conversion modes are supported
(see config ``conversion.cine_mode``):

* ``whole_volume`` — emit one 3D volume per case (axis 2 left flattened). This
  always pairs image/label exactly and runs in nnU-Net ``3d_fullres``.
* ``per_timepoint`` — reshape using the slice-info and emit one 3D
  ``(X, Y, slices)`` volume per timepoint. Requires a verified axis order.

LGE volumes are genuine 3D and are copied through unchanged.
"""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.config import Config
from src.data.metadata_parser import CaseRecord, parse_subproblem
from src.data.registry import SubProblem
from src.utils.io import load_array, load_json, load_nifti, save_json, save_nifti

logger = logging.getLogger(__name__)


@dataclass
class ConversionResult:
    """Summary of a single sub-problem conversion."""

    sub_problem: str
    task_name: str
    n_cases: int
    n_images_written: int
    n_labels_written: int
    skipped: list[str]

    @property
    def ok(self) -> bool:
        return self.n_images_written == self.n_labels_written and self.n_images_written > 0


class NNUNetConverter:
    """Convert sub-problems to nnU-Net v2 raw datasets."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.raw_root = cfg.paths.nnunet_raw_data
        self.cine_mode = str(cfg.conversion.get("cine_mode", "whole_volume"))
        self.axis_order = str(cfg.conversion.get("cine_axis_order", "time_major"))
        self._slice_info: dict[str, int] | None = None

    # --- slice info ---------------------------------------------------------
    def _load_slice_info(self) -> dict[str, int]:
        if self._slice_info is None:
            key = "cine_sax_slice_info"
            try:
                path = self.cfg.metadata_path(key)
                self._slice_info = {str(k): int(v) for k, v in load_json(path).items()}
            except Exception as exc:  # missing/unreadable -> empty
                logger.warning("Could not load CINE slice info: %s", exc)
                self._slice_info = {}
        return self._slice_info

    # --- public API ---------------------------------------------------------
    def convert(self, sp: SubProblem) -> ConversionResult:
        """Convert one sub-problem to an nnU-Net raw dataset."""
        records = parse_subproblem(self.cfg, sp)
        dataset_dir = self.raw_root / sp.task_name
        images_dir = dataset_dir / "imagesTr"
        labels_dir = dataset_dir / "labelsTr"
        for d in (images_dir, labels_dir):
            d.mkdir(parents=True, exist_ok=True)

        n_img = n_lbl = 0
        skipped: list[str] = []
        for rec in tqdm(records, desc=f"convert {sp.name}", unit="case"):
            try:
                wi, wl = self._convert_case(sp, rec, images_dir, labels_dir)
                n_img += wi
                n_lbl += wl
            except Exception as exc:
                logger.warning("[%s] case %s failed: %s", sp.name, rec.case_id, exc)
                skipped.append(rec.case_id)

        self._write_dataset_json(sp, dataset_dir, labels_dir)
        result = ConversionResult(
            sub_problem=sp.name,
            task_name=sp.task_name,
            n_cases=len(records),
            n_images_written=n_img,
            n_labels_written=n_lbl,
            skipped=skipped,
        )
        logger.info(
            "[%s] wrote %d images / %d labels (%d cases, %d skipped)",
            sp.name, n_img, n_lbl, len(records), len(skipped),
        )
        return result

    # --- per-case conversion ------------------------------------------------
    def _convert_case(
        self, sp: SubProblem, rec: CaseRecord, images_dir: Path, labels_dir: Path
    ) -> tuple[int, int]:
        if not rec.anno_path.exists():
            raise FileNotFoundError(f"annotation missing: {rec.anno_path}")

        if sp.sequence == "lge":
            return self._copy_3d(sp, rec, images_dir, labels_dir)

        # CINE
        if self.cine_mode == "per_timepoint" and sp.view == "SAX":
            return self._convert_cine_per_timepoint(sp, rec, images_dir, labels_dir)
        return self._copy_3d(sp, rec, images_dir, labels_dir)

    def _copy_3d(
        self, sp: SubProblem, rec: CaseRecord, images_dir: Path, labels_dir: Path
    ) -> tuple[int, int]:
        """Convert a case as a single 3D volume (image + label)."""
        stem = f"{sp.name}_{rec.case_id}"
        img_out = images_dir / f"{stem}_0000.nii.gz"
        lbl_out = labels_dir / f"{stem}.nii.gz"

        img = load_nifti(rec.image_path)
        lbl = load_nifti(rec.anno_path)
        img_arr = np.asanyarray(img.dataobj)
        lbl_arr = np.asanyarray(lbl.dataobj).astype(np.uint8)

        if img_arr.shape != lbl_arr.shape:
            raise ValueError(
                f"shape mismatch image{img_arr.shape} != label{lbl_arr.shape}"
            )
        self._check_labels(sp, lbl_arr)

        save_nifti(img_arr.astype(np.float32), img_out, reference=img)
        save_nifti(lbl_arr, lbl_out, reference=lbl)
        return 1, 1

    def _convert_cine_per_timepoint(
        self, sp: SubProblem, rec: CaseRecord, images_dir: Path, labels_dir: Path
    ) -> tuple[int, int]:
        """Reshape (X, Y, slices*timepoints) and emit one volume per timepoint."""
        img = load_nifti(rec.image_path)
        lbl = load_nifti(rec.anno_path)
        img_arr = np.asanyarray(img.dataobj).astype(np.float32)
        lbl_arr = np.asanyarray(lbl.dataobj).astype(np.uint8)
        if img_arr.shape != lbl_arr.shape:
            raise ValueError("image/label shape mismatch")

        n_tp = self._load_slice_info().get(rec.case_id)
        z = img_arr.shape[2]
        if not n_tp or z % n_tp != 0:
            logger.warning(
                "[%s] case %s: slice-info=%s not divisible into z=%d; "
                "falling back to whole_volume.", sp.name, rec.case_id, n_tp, z,
            )
            return self._copy_3d(sp, rec, images_dir, labels_dir)

        n_slices = z // n_tp
        if self.axis_order == "time_major":
            shape4d = (img_arr.shape[0], img_arr.shape[1], n_tp, n_slices)
            tp_axis = 2
        else:  # slice_major
            shape4d = (img_arr.shape[0], img_arr.shape[1], n_slices, n_tp)
            tp_axis = 3
        img4d = img_arr.reshape(shape4d)
        lbl4d = lbl_arr.reshape(shape4d)

        written = 0
        for t in range(n_tp):
            img_t = np.take(img4d, t, axis=tp_axis)
            lbl_t = np.take(lbl4d, t, axis=tp_axis)
            if not lbl_t.any():  # skip unannotated timepoints
                continue
            self._check_labels(sp, lbl_t)
            stem = f"{sp.name}_{rec.case_id}_t{t:02d}"
            save_nifti(img_t.astype(np.float32), images_dir / f"{stem}_0000.nii.gz", reference=img)
            save_nifti(lbl_t.astype(np.uint8), labels_dir / f"{stem}.nii.gz", reference=lbl)
            written += 1
        return written, written

    # --- helpers ------------------------------------------------------------
    def _check_labels(self, sp: SubProblem, lbl_arr: np.ndarray) -> None:
        """Warn if labels fall outside the sub-problem's declared set."""
        present = set(int(v) for v in np.unique(lbl_arr))
        allowed = set(sp.labels.keys())
        unexpected = present - allowed
        if unexpected:
            logger.warning(
                "[%s] unexpected label values %s (allowed %s)",
                sp.name, sorted(unexpected), sorted(allowed),
            )

    def _write_dataset_json(self, sp: SubProblem, dataset_dir: Path, labels_dir: Path) -> None:
        """Write the nnU-Net **v1** ``dataset.json`` for this sub-problem.

        The v1 schema uses ``modality`` (not ``channel_names``), ``labels`` mapped
        ``index -> name``, and an explicit ``training`` list whose ``image`` entries
        reference the base name (without the ``_0000`` modality suffix).
        """
        stems = sorted(p.name[: -len(".nii.gz")] for p in labels_dir.glob("*.nii.gz"))
        training = [
            {"image": f"./imagesTr/{stem}.nii.gz", "label": f"./labelsTr/{stem}.nii.gz"}
            for stem in stems
        ]
        dataset_json = {
            "name": sp.name,
            "description": f"CMR-MULTI {sp.sequence.upper()} {sp.view} segmentation",
            "tensorImageSize": "3D",
            "reference": "CMR-MULTI Challenge (MICCAI 2026)",
            "licence": "",
            "release": "1.0",
            "modality": sp.modality_dict(),
            "labels": sp.labels_index_to_name(),
            "numTraining": len(stems),
            "numTest": 0,
            "training": training,
            "test": [],
        }
        save_json(dataset_json, dataset_dir / "dataset.json")


def convert_all(cfg: Config, subproblems: list[SubProblem]) -> list[ConversionResult]:
    """Convert a list of sub-problems and return their results."""
    converter = NNUNetConverter(cfg)
    return [converter.convert(sp) for sp in subproblems]
