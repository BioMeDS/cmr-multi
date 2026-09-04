"""Single source of truth for the 7 CMR-MULTI sub-problems.

Each sub-problem is an independent segmentation task with its own label map and
class count. Label definitions live ONLY here — every other module derives class
counts and names from this registry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class SubProblem:
    """Definition of a single segmentation sub-problem.

    Attributes:
        name: Short identifier, e.g. ``"cine_sax"``.
        dataset_id: nnU-Net dataset id (e.g. 101).
        task: Challenge task number (1 = CINE, 2 = LGE).
        sequence: ``"cine"`` or ``"lge"``.
        view: Imaging view: ``"SAX"`` | ``"2CH"`` | ``"4CH"`` | ``"RAS"``.
        relative_path: Folder under ``data_root`` holding ``image/`` and ``anno/``.
        labels: Mapping of integer label -> structure name (includes background 0).
        metadata_sheet: Sheet name in the sequence workbook for this view.
        metadata_workbook_key: Key in config ``metadata`` for the workbook file.
        clinical_column: Optional clinical column on this sheet (e.g. ``"LVEF"``).
    """

    name: str
    dataset_id: int
    task: int
    sequence: str
    view: str
    relative_path: str
    labels: Mapping[int, str]
    metadata_sheet: str
    metadata_workbook_key: str
    configuration: str = "3d_fullres"  # "2d" for LAX views, "3d_fullres" for SAX
    clinical_column: str | None = None

    @property
    def n_channels_out(self) -> int:
        """Number of output channels (foreground classes + background)."""
        return len(self.labels)

    @property
    def n_classes(self) -> int:
        """Number of foreground classes (excludes background label 0)."""
        return len(self.labels) - 1

    @property
    def task_name(self) -> str:
        """nnU-Net v1 task folder name, e.g. ``Task101_cine_sax``."""
        return f"Task{self.dataset_id}_{self.name}"

    @property
    def validation_relative_path(self) -> str:
        """Folder under ``validation_root`` holding ``image/`` and ``anno/``.

        The released validation set mirrors the training layout with a ``_VAL``
        suffix, e.g. ``CINE_MULTI/SAX_TR`` -> ``CINE_MULTI/SAX_VAL``.
        """
        return f"{self.relative_path.removesuffix('_TR')}_VAL"

    @property
    def foreground_labels(self) -> dict[int, str]:
        """Label -> name for foreground structures only (background dropped)."""
        return {index: name for index, name in self.labels.items() if index != 0}

    @property
    def channel_name(self) -> str:
        """Input modality channel name used in dataset.json."""
        return "CINE" if self.sequence == "cine" else "LGE"

    def labels_index_to_name(self) -> dict[str, str]:
        """Map ``"label index" -> structure name`` (nnU-Net v1 dataset.json)."""
        return {str(k): v for k, v in self.labels.items()}

    def modality_dict(self) -> dict[str, str]:
        """nnU-Net v1 ``modality`` map ``{"0": "CINE"|"LGE"}``."""
        return {"0": self.channel_name}


def _freeze(labels: dict[int, str]) -> Mapping[int, str]:
    return MappingProxyType(dict(labels))


# --- The 7 sub-problems ------------------------------------------------------
# Label maps transcribed exactly from the challenge specification.
REGISTRY: dict[str, SubProblem] = {
    "cine_sax": SubProblem(
        name="cine_sax",
        dataset_id=101,
        task=1,
        sequence="cine",
        view="SAX",
        relative_path="CINE_MULTI/SAX_TR",
        labels=_freeze({0: "background", 1: "lv_myo", 2: "lv_cavity", 3: "rv_cavity"}),
        metadata_sheet="SAX",
        metadata_workbook_key="cine_workbook",
        clinical_column="LVEF",
    ),
    "cine_2ch": SubProblem(
        name="cine_2ch",
        dataset_id=102,
        task=1,
        sequence="cine",
        view="2CH",
        relative_path="CINE_MULTI/2CH_TR",
        labels=_freeze({0: "background", 1: "lv_cavity", 2: "lv_myo"}),
        metadata_sheet="2CH",
        metadata_workbook_key="cine_workbook",
        configuration="2d",
    ),
    "cine_4ch": SubProblem(
        name="cine_4ch",
        dataset_id=103,
        task=1,
        sequence="cine",
        view="4CH",
        relative_path="CINE_MULTI/4CH_TR",
        labels=_freeze(
            {0: "background", 1: "lv_cavity", 2: "lv_myo", 3: "rv_cavity", 4: "ra", 5: "la"}
        ),
        metadata_sheet="4CH",
        metadata_workbook_key="cine_workbook",
        configuration="2d",
    ),
    "lge_sax": SubProblem(
        name="lge_sax",
        dataset_id=201,
        task=2,
        sequence="lge",
        view="SAX",
        relative_path="LGE_MULTI/SAX_TR",
        labels=_freeze(
            {0: "background", 1: "lv_cavity", 2: "lv_myo", 3: "scar", 4: "rv_cavity"}
        ),
        metadata_sheet="SAX",
        metadata_workbook_key="lge_workbook",
        clinical_column="Scar_Quality",
    ),
    "lge_2ch": SubProblem(
        name="lge_2ch",
        dataset_id=202,
        task=2,
        sequence="lge",
        view="2CH",
        relative_path="LGE_MULTI/2CH_TR",
        labels=_freeze({0: "background", 1: "lv_cavity", 2: "lv_myo", 3: "scar"}),
        metadata_sheet="2CH",
        metadata_workbook_key="lge_workbook",
        configuration="2d",
    ),
    "lge_4ch": SubProblem(
        name="lge_4ch",
        dataset_id=203,
        task=2,
        sequence="lge",
        view="4CH",
        relative_path="LGE_MULTI/4CH_TR",
        labels=_freeze(
            {0: "background", 1: "lv_cavity", 2: "lv_myo", 3: "scar", 4: "rv_cavity"}
        ),
        metadata_sheet="4CH",
        metadata_workbook_key="lge_workbook",
        configuration="2d",
    ),
    "lge_ras": SubProblem(
        name="lge_ras",
        dataset_id=204,
        task=2,
        sequence="lge",
        view="RAS",
        relative_path="LGE_MULTI/RAS_TR",
        labels=_freeze({0: "background", 1: "right_atrium"}),
        metadata_sheet="RAS",
        metadata_workbook_key="lge_workbook",
        configuration="2d",
    ),
}


def get_subproblem(name: str) -> SubProblem:
    """Look up a sub-problem by name, with a helpful error on miss."""
    try:
        return REGISTRY[name]
    except KeyError as exc:
        raise KeyError(
            f"Unknown sub-problem '{name}'. Known: {sorted(REGISTRY)}"
        ) from exc


def by_dataset_id(dataset_id: int) -> SubProblem:
    """Look up a sub-problem by its nnU-Net dataset id."""
    for sp in REGISTRY.values():
        if sp.dataset_id == dataset_id:
            return sp
    raise KeyError(f"No sub-problem with dataset_id {dataset_id}")


ALL_NAMES: tuple[str, ...] = tuple(REGISTRY.keys())
