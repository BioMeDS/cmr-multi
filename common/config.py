# ============================================================================
# common/config.py
#
# Purpose:
#   Single entry point for reading `config.yaml`. Resolves all paths relative
#   to the repository root, exposes a typed `Config` object, and provides
#   convenience accessors for sequence/view folders and per-dataset label
#   tables. NOTHING in the pipeline should hard-code a path or dataset ID;
#   everything flows from here.
#
# Inputs:   config.yaml (path auto-discovered, or passed explicitly).
# Outputs:  a `Config` dataclass + helper dicts.
# Pipeline: imported by every stage (inspect, convert, train, predict, eval).
# ============================================================================
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml


def _repo_root() -> Path:
    """Repository root = directory that contains config.yaml (this file's parent's parent)."""
    return Path(__file__).resolve().parent.parent


@dataclass
class Config:
    """Parsed view of config.yaml with repo-root-relative paths resolved to absolute."""

    raw: Dict[str, Any]
    repo_root: Path
    config_path: Path

    # ---- path helpers -------------------------------------------------------
    def _resolve(self, p: str) -> Path:
        """Resolve a config path: absolute stays absolute; relative is anchored at repo root."""
        path = Path(os.path.expanduser(p))
        return path if path.is_absolute() else (self.repo_root / path).resolve()

    @property
    def data_root(self) -> Path:
        return self._resolve(self.raw["paths"]["data_root"])

    @property
    def nnunet_raw(self) -> Path:
        return self._resolve(self.raw["paths"]["nnUNet_raw"])

    @property
    def nnunet_preprocessed(self) -> Path:
        return self._resolve(self.raw["paths"]["nnUNet_preprocessed"])

    @property
    def nnunet_results(self) -> Path:
        return self._resolve(self.raw["paths"]["nnUNet_results"])

    # ---- sequence / view helpers -------------------------------------------
    @property
    def sequences(self) -> Dict[str, Any]:
        return self.raw["sequences"]

    @property
    def image_subdir(self) -> str:
        return self.raw["sequences"]["image_subdir"]

    @property
    def anno_subdir(self) -> str:
        return self.raw["sequences"]["anno_subdir"]

    def sequence_names(self) -> List[str]:
        """e.g. ['CINE', 'LGE'] (excludes the image/anno subdir keys)."""
        return [k for k, v in self.sequences.items() if isinstance(v, dict)]

    def view_dir(self, sequence: str, view: str) -> Path:
        """Absolute path to a view folder, e.g. <data_root>/CINE_MULTI/SAX_TR."""
        return self.data_root / self.sequences[sequence]["folder"] / view

    def image_dir(self, sequence: str, view: str) -> Path:
        return self.view_dir(sequence, view) / self.image_subdir

    def anno_dir(self, sequence: str, view: str) -> Path:
        return self.view_dir(sequence, view) / self.anno_subdir

    def xlsx_path(self, sequence: str) -> Path:
        return self.data_root / self.sequences[sequence]["folder"] / self.sequences[sequence]["xlsx"]

    # ---- dataset helpers ----------------------------------------------------
    @property
    def datasets(self) -> Dict[str, Any]:
        return self.raw["datasets"]

    def dataset_for(self, sequence: str, view: str) -> str:
        """Return the PRIMARY nnU-Net dataset for a (sequence, view) pair.

        Datasets with role != 'primary' (e.g. the scar cascade ROI dataset) are
        skipped so view routing stays unambiguous.
        """
        for name, spec in self.datasets.items():
            if spec.get("role", "primary") != "primary":
                continue
            if spec["sequence"] == sequence and spec["view"] == view:
                return name
        raise KeyError(f"No dataset configured for sequence={sequence} view={view}")

    # ---- misc ---------------------------------------------------------------
    def get(self, *keys: str, default: Any = None) -> Any:
        """Nested lookup, e.g. cfg.get('evaluation', 'seed')."""
        node: Any = self.raw
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node


def load_config(path: str | os.PathLike | None = None) -> Config:
    """
    Load and parse config.yaml.

    Args:
        path: explicit path to a config file. If None, looks for CMR_CONFIG env
              var, then `config.yaml` at the repo root.

    Returns:
        A `Config` object with resolved absolute paths.
    """
    repo = _repo_root()
    if path is None:
        path = os.environ.get("CMR_CONFIG", str(repo / "config.yaml"))
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"config not found: {config_path}")
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)
    return Config(raw=raw, repo_root=repo, config_path=config_path)


def export_nnunet_env(cfg: Config) -> Dict[str, str]:
    """
    Set the three nnU-Net env vars from config and return them. Call this
    before invoking any nnU-Net CLI/API so paths stay consistent.
    """
    env = {
        "nnUNet_raw": str(cfg.nnunet_raw),
        "nnUNet_preprocessed": str(cfg.nnunet_preprocessed),
        "nnUNet_results": str(cfg.nnunet_results),
    }
    os.environ.update(env)
    return env


if __name__ == "__main__":
    # Quick self-test: print resolved paths.
    cfg = load_config()
    print(f"repo_root           : {cfg.repo_root}")
    print(f"data_root           : {cfg.data_root}  (exists={cfg.data_root.exists()})")
    print(f"nnUNet_raw          : {cfg.nnunet_raw}")
    print(f"sequences           : {cfg.sequence_names()}")
    for seq in cfg.sequence_names():
        for view in cfg.sequences[seq]["views"]:
            d = cfg.dataset_for(seq, view)
            print(f"  {seq:5s} {view:7s} -> {d}  (image_dir exists={cfg.image_dir(seq, view).exists()})")
