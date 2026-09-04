"""Route an image file to the sub-problem it belongs to.

Routing is filename/path driven. CMR-MULTI files are named like
``CINE_SAX_001.nii.gz`` / ``LGE_RAS_012.nii.gz``, so the sequence and view are
encoded directly in the stem. A path-based fallback inspects parent folders
(e.g. ``CINE_MULTI/SAX_TR``) when the name is uninformative.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from src.data.registry import REGISTRY, SubProblem

logger = logging.getLogger(__name__)

_SEQ_TOKENS = {"CINE": "cine", "LGE": "lge"}
_VIEW_TOKENS = ("SAX", "2CH", "4CH", "RAS")


def _match(sequence: str, view: str) -> SubProblem | None:
    for sp in REGISTRY.values():
        if sp.sequence == sequence and sp.view == view:
            return sp
    return None


def route(image_path: str | Path) -> SubProblem:
    """Return the :class:`SubProblem` an image belongs to.

    Args:
        image_path: Path to an image NIfTI.

    Returns:
        The matching sub-problem.

    Raises:
        ValueError: If sequence/view cannot be determined.
    """
    path = Path(image_path)
    text = path.name.upper()
    parents = "/".join(p.upper() for p in path.parts)

    sequence: str | None = None
    for token, seq in _SEQ_TOKENS.items():
        if token in text or token in parents:
            sequence = seq
            break

    view: str | None = None
    for token in _VIEW_TOKENS:
        # word-boundary match avoids '4CH' matching inside unrelated strings
        if re.search(rf"(?<![0-9A-Z]){token}(?![0-9A-Z])", text) or token in parents:
            view = token
            break

    if sequence and view:
        sp = _match(sequence, view)
        if sp is not None:
            return sp

    raise ValueError(
        f"Could not route '{path.name}' (sequence={sequence}, view={view}). "
        f"Expected name/path to contain CINE|LGE and one of {_VIEW_TOKENS}."
    )


def try_route(image_path: str | Path) -> SubProblem | None:
    """Like :func:`route` but returns None instead of raising."""
    try:
        return route(image_path)
    except ValueError:
        logger.warning("Unroutable image: %s", image_path)
        return None
