# ============================================================================
# common/postprocess_run.py
#
# Purpose:
#   Apply a list of anatomical post-processing rules (postprocess_anatomy.apply_rules)
#   to a folder of predicted label NIfTIs, preserving geometry. Loads each
#   dataset's structures.json so rules can be written with CANONICAL names.
#
# Inputs:   predicted masks folder + a rules list (from task*/postprocess.py).
# Outputs:  cleaned masks in an output folder (same affine as input).
# Pipeline: milestone 4; called by task postprocess CLIs and the Docker entry.
# ============================================================================
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .config import Config
from .io import load_label, save_like
from .postprocess_anatomy import apply_rules


def load_structures(cfg: Config, dataset: str) -> Dict[int, str]:
    """Read structures.json (written at conversion) -> {network_index: canonical}."""
    path = cfg.nnunet_raw / dataset / "structures.json"
    raw = json.loads(path.read_text())
    return {int(k): v for k, v in raw.items()}


def postprocess_folder(cfg: Config, dataset: str, in_dir: Path, out_dir: Path,
                       rules: List[dict], verbose: bool = True) -> Path:
    """Apply `rules` to every *.nii.gz in `in_dir`, writing to `out_dir`."""
    structures = load_structures(cfg, dataset)
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    masks = sorted(in_dir.glob("*.nii.gz"))
    for p in masks:
        vol = load_label(p)
        cleaned = apply_rules(vol.data, structures, rules)
        save_like(cleaned, vol, out_dir / p.name, dtype="uint8")
        if verbose:
            print(f"  postproc {p.name}")
    if verbose:
        print(f"[done] {dataset}: post-processed {len(masks)} masks -> {out_dir}")
    return out_dir
