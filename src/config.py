"""Typed configuration loaded from a YAML file.

Every other module imports :class:`Config` and reads paths/hyper-parameters
from it. Paths are never constructed by hand elsewhere in the codebase.

String values support shell-style environment expansion, so a checkout can be
run on a different machine without editing the YAML::

    paths:
      results_folder: "${CMR_RESULTS:-${HOME}/cmr/results}"

``${VAR}`` substitutes the variable and fails loudly if it is unset;
``${VAR:-fallback}`` substitutes the fallback instead. ``~`` is expanded in
path fields.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_VAR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or references unset vars."""


def _find_closing_brace(value: str, start: int, *, origin: str) -> int:
    """Index of the ``}`` closing the ``${`` that starts at ``start``.

    Brace depth is tracked so that nested references such as
    ``${A:-${B:-/fallback}/sub}`` resolve to the outermost pair rather than the
    first ``}`` encountered.

    Raises:
        ConfigError: If the reference is unterminated.
    """
    depth = 0
    index = start
    while index < len(value):
        if value.startswith("${", index):
            depth += 1
            index += 2
            continue
        if value[index] == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    raise ConfigError(f"Config key '{origin}': unterminated '${{' in {value!r}")


def _expand_env(value: str, *, origin: str) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}`` references in a string.

    Defaults may themselves contain references, so a config can degrade through
    several fallbacks before reaching a literal path.

    Args:
        value: Raw string from the YAML file.
        origin: Dotted key path, used to make errors actionable.

    Returns:
        The expanded string.

    Raises:
        ConfigError: If a referenced variable is unset and has no default, or a
            reference is malformed.
    """
    out: list[str] = []
    index = 0
    while index < len(value):
        opening = value.find("${", index)
        if opening == -1:
            out.append(value[index:])
            break
        out.append(value[index:opening])
        closing = _find_closing_brace(value, opening, origin=origin)
        body = value[opening + 2 : closing]

        name, separator, default = body.partition(":-")
        if not _VAR_NAME.fullmatch(name):
            raise ConfigError(
                f"Config key '{origin}': malformed variable reference '${{{body}}}'"
            )
        if name in os.environ:
            out.append(os.environ[name])
        elif separator:
            out.append(_expand_env(default, origin=origin))
        else:
            raise ConfigError(
                f"Config key '{origin}' references environment variable "
                f"'${{{name}}}', which is not set. Either export it or give it a "
                f"default with ${{{name}:-/some/path}}."
            )
        index = closing + 1
    return "".join(out)


def _expand_tree(node: Any, *, origin: str = "") -> Any:
    """Recursively expand environment references in every string in a tree."""
    if isinstance(node, str):
        return _expand_env(node, origin=origin or "<root>")
    if isinstance(node, dict):
        return {k: _expand_tree(v, origin=f"{origin}.{k}" if origin else k)
                for k, v in node.items()}
    if isinstance(node, list):
        return [_expand_tree(v, origin=f"{origin}[{i}]") for i, v in enumerate(node)]
    return node


@dataclass(frozen=True)
class Paths:
    """Filesystem locations used throughout the pipeline (nnU-Net v1 layout)."""

    data_root: Path
    project_root: Path
    nnunet_raw_data_base: Path
    nnunet_preprocessed: Path
    results_folder: Path
    output_dir: Path
    logs_dir: Path
    #: Root of the released validation set (``<seq>_MULTI/<VIEW>_VAL/{image,anno}``).
    #: Optional: only inference and scoring need it.
    validation_root: Path | None = None

    # Directories that must already exist (inputs we read from).
    _REQUIRED = ("data_root",)
    # Directories we are happy to create on demand (outputs we write to).
    _CREATABLE = (
        "nnunet_raw_data_base",
        "nnunet_preprocessed",
        "results_folder",
        "output_dir",
        "logs_dir",
    )

    @property
    def nnunet_raw_data(self) -> Path:
        """nnU-Net v1 raw task root: ``<raw_data_base>/nnUNet_raw_data``."""
        return self.nnunet_raw_data_base / "nnUNet_raw_data"

    def validate(self, *, create_outputs: bool = True) -> None:
        """Validate input paths exist and optionally create output dirs.

        Args:
            create_outputs: When True, create writable output directories that
                are missing instead of raising.

        Raises:
            FileNotFoundError: If a required input path does not exist.
        """
        for name in self._REQUIRED:
            p: Path = getattr(self, name)
            if not p.exists():
                raise FileNotFoundError(f"Required path '{name}' does not exist: {p}")
        if create_outputs:
            for name in self._CREATABLE:
                p = getattr(self, name)
                p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Config:
    """Top-level configuration object.

    Construct via :meth:`from_yaml`. Sub-sections are kept as plain dicts so the
    YAML stays the single place hyper-parameters are declared; typed accessors
    are provided for the values used most often.
    """

    paths: Paths
    metadata: dict[str, Any]
    conversion: dict[str, Any]
    mednext: dict[str, Any]
    training: dict[str, Any]
    inference: dict[str, Any]
    postprocessing: dict[str, Any]
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_yaml(cls, path: str | Path, *, validate: bool = True) -> "Config":
        """Load a :class:`Config` from a YAML file.

        Args:
            path: Path to the YAML configuration file.
            validate: When True, validate input paths and create output dirs.

        Returns:
            A populated, frozen :class:`Config`.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            data: dict[str, Any] = yaml.safe_load(fh)
        data = _expand_tree(data)

        try:
            p = data["paths"]
        except KeyError as exc:
            raise ConfigError(f"{path}: missing required 'paths' section") from exc

        def _path(key: str) -> Path:
            try:
                return Path(p[key]).expanduser()
            except KeyError as exc:
                raise ConfigError(f"{path}: missing required key 'paths.{key}'") from exc

        paths = Paths(
            data_root=_path("data_root"),
            project_root=_path("project_root"),
            nnunet_raw_data_base=_path("nnunet_raw_data_base"),
            nnunet_preprocessed=_path("nnunet_preprocessed"),
            results_folder=_path("results_folder"),
            output_dir=_path("output_dir"),
            logs_dir=_path("logs_dir"),
            validation_root=Path(p["validation_root"]).expanduser()
            if p.get("validation_root")
            else None,
        )
        cfg = cls(
            paths=paths,
            metadata=data.get("metadata", {}),
            conversion=data.get("conversion", {}),
            mednext=data.get("mednext", {}),
            training=data.get("training", {}),
            inference=data.get("inference", {}),
            postprocessing=data.get("postprocessing", {}),
            raw=data,
        )
        if validate:
            cfg.paths.validate()
        return cfg

    # --- convenience accessors -------------------------------------------------
    def metadata_path(self, key: str) -> Path:
        """Absolute path to a metadata file declared under ``metadata``."""
        return self.paths.data_root / self.metadata[key]

    @property
    def n_folds(self) -> int:
        return int(self.training.get("n_folds", 5))

    @property
    def random_seed(self) -> int:
        return int(self.training.get("random_seed", 42))

    @property
    def plans_identifier(self) -> str:
        """nnU-Net plans identifier shared by every sub-problem."""
        return str(self.mednext["plans_identifier"])

    @property
    def checkpoint_name(self) -> str:
        """Checkpoint stem used to decide whether a fold finished training."""
        return str(self.mednext.get("checkpoint_name", "model_final_checkpoint"))

    def trainer_for(self, configuration: str) -> str:
        """Trainer class name for an nnU-Net configuration.

        The mapping lives under ``mednext.trainers`` so that swapping a backbone
        is a config edit rather than a code change. Kept keyed by configuration
        (``"2d"`` / ``"3d_fullres"``) rather than by sub-problem, so config does
        not need to know about the registry.

        Raises:
            ConfigError: If no trainer is declared for the configuration.
        """
        trainers = self.mednext.get("trainers", {})
        try:
            return str(trainers[configuration])
        except KeyError as exc:
            raise ConfigError(
                f"No trainer declared for configuration '{configuration}'. "
                f"Add it under 'mednext.trainers' (have: {sorted(trainers)})."
            ) from exc

    def max_epochs_for(self, configuration: str) -> int:
        """Epoch budget for an nnU-Net configuration."""
        key = "max_epochs_2d" if configuration == "2d" else "max_epochs_3d"
        return int(self.mednext.get(key, 200))
