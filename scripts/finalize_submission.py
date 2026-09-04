#!/usr/bin/env python3
# ============================================================================
# scripts/finalize_submission.py
#
# Purpose:
#   Renumber a produced /output folder into the IDs the MWM2026 / CMR-MULTI
#   scorer expects, so validation submissions don't score all-zero (organizing-
#   committee reminder, 2026-07-03: released IDs are OFFSET from the scoring GT
#   IDs). Renames prediction .nii.gz files AND the keys inside ef_predictions.json
#   / mass_predictions.json to sequential 001..N in ID order, per the rule
#   "rename your prediction files according to ID numerical order".
#
#   Reference mapping from the email (auto-derived here, then checked against these):
#     task1_cine SAX/2CH/4CH : 106–120 -> 001–015
#     task2_lge  SAX/2CH/4CH : 041–047 -> 001–007
#     task2_lge  RAS         : 081–094 -> 001–014
#
#   SAFE BY DESIGN: reads the source /output read-only and writes a NEW folder
#   (default <input>_submission), leaving the original untouched. Dry-run by
#   default — prints the full old->new table; pass --apply to write.
#
# Run:
#   dry run : .venv/bin/python scripts/finalize_submission.py --input /path/to/output
#   apply   : .venv/bin/python scripts/finalize_submission.py --input /path/to/output --apply
#   options : --dest DIR         (default: <input>_submission)
#             --name-style {keep-prefix,number}
#                 keep-prefix (default): CINE_SAX_106 -> CINE_SAX_001
#                 number               : CINE_SAX_106 -> 001
#             --pad N             (zero-pad width, default 3)
#
#   ⚠️ Confirm against the official website whether the scorer wants file/key names
#   like `CINE_SAX_001` (keep-prefix) or bare `001` (number), then pick --name-style.
# ============================================================================
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Official submission layout: task folder -> view subfolders.
TASK_VIEWS = {
    "task1_cine": ["SAX", "2CH", "4CH"],
    "task2_lge": ["SAX", "2CH", "4CH", "RAS"],
}
# JSON prediction files and which task-level SAX mapping their keys follow.
TASK_JSON = {"task1_cine": "ef_predictions.json", "task2_lge": "mass_predictions.json"}
# Sanity-check ranges from the committee email (released low id -> count).
EXPECTED = {
    ("task1_cine", "SAX"): (106, 15), ("task1_cine", "2CH"): (106, 15),
    ("task1_cine", "4CH"): (106, 15),
    ("task2_lge", "SAX"): (41, 7), ("task2_lge", "2CH"): (41, 7),
    ("task2_lge", "4CH"): (41, 7), ("task2_lge", "RAS"): (81, 14),
}

_NUM = re.compile(r"(\d+)(?!.*\d)")  # last run of digits in a string


def _extract_id(stem: str) -> Optional[int]:
    m = _NUM.search(stem)
    return int(m.group(1)) if m else None


def _new_stem(old_stem: str, new_id: int, style: str, pad: int) -> str:
    num = f"{new_id:0{pad}d}"
    if style == "number":
        return num
    # keep-prefix: replace the last digit-run in place, preserving any prefix.
    return _NUM.sub(num, old_stem, count=1) if _NUM.search(old_stem) else num


def _view_mapping(view_dir: Path, style: str, pad: int) -> Tuple[Dict[str, str], Dict[int, int], List[str]]:
    """Return (old_stem->new_stem, old_id->new_id, warnings) for one view folder."""
    warns: List[str] = []
    files = sorted(view_dir.glob("*.nii.gz"))
    ided = []
    for f in files:
        stem = f.name[:-len(".nii.gz")]
        oid = _extract_id(stem)
        if oid is None:
            warns.append(f"  ! {f.name}: no numeric id found — left unchanged")
            continue
        ided.append((oid, stem))
    ided.sort(key=lambda t: t[0])  # ID numerical order
    stem_map: Dict[str, str] = {}
    id_map: Dict[int, int] = {}
    for new_id, (oid, stem) in enumerate(ided, start=1):
        stem_map[stem] = _new_stem(stem, new_id, style, pad)
        id_map[oid] = new_id
    return stem_map, id_map, warns


def _remap_json(src: Path, stem_map: Dict[str, str], id_map: Dict[int, int]) -> Tuple[dict, List[str]]:
    """Rewrite a {key: value} predictions JSON, mapping keys via stem then id."""
    warns: List[str] = []
    data = json.loads(src.read_text())
    out = {}
    for k, v in data.items():
        if k in stem_map:                       # key is a full stem (e.g. CINE_SAX_106)
            out[stem_map[k]] = v
        else:                                    # fall back to numeric id remap
            oid = _extract_id(str(k))
            if oid is not None and oid in id_map:
                out[re.sub(r"\d+", f"{id_map[oid]:03d}", str(k), count=1)
                    if _NUM.search(str(k)) else str(id_map[oid])] = v
            else:
                warns.append(f"  ! {src.name}: key '{k}' has no matching mask — copied as-is")
                out[k] = v
    return out, warns


def main() -> int:
    ap = argparse.ArgumentParser(description="Renumber a /output folder for MWM2026 submission.")
    ap.add_argument("--input", required=True, help="produced /output folder")
    ap.add_argument("--dest", default=None, help="destination folder (default <input>_submission)")
    ap.add_argument("--name-style", choices=["keep-prefix", "number"], default="keep-prefix")
    ap.add_argument("--pad", type=int, default=3)
    ap.add_argument("--apply", action="store_true", help="write the destination (default: dry run)")
    args = ap.parse_args()

    src_root = Path(args.input).resolve()
    if not src_root.is_dir():
        print(f"ERROR: input folder not found: {src_root}"); return 2
    dest_root = Path(args.dest).resolve() if args.dest else src_root.parent / f"{src_root.name}_submission"

    print(f"source : {src_root}")
    print(f"dest   : {dest_root}   (dry-run: {not args.apply}, name-style: {args.name_style})\n")

    all_warns: List[str] = []
    plan: List[Tuple[Path, Path]] = []       # (src_file, dest_file) copies
    json_plan: List[Tuple[Path, dict]] = []  # (dest_json, remapped_data)

    for task, views in TASK_VIEWS.items():
        task_dir = src_root / task
        if not task_dir.is_dir():
            continue
        sax_stem_map: Dict[str, str] = {}
        sax_id_map: Dict[int, int] = {}
        for view in views:
            vdir = task_dir / view
            if not vdir.is_dir():
                continue
            stem_map, id_map, warns = _view_mapping(vdir, args.name_style, args.pad)
            all_warns += warns
            if view == "SAX":
                sax_stem_map, sax_id_map = stem_map, id_map
            # range sanity-check against the email
            exp = EXPECTED.get((task, view))
            if exp and id_map:
                lo, cnt = min(id_map), len(id_map)
                if (lo, cnt) != exp:
                    all_warns.append(f"  ! {task}/{view}: detected released low-id={lo}, "
                                     f"count={cnt}; email expects {exp} — verify.")
            print(f"[{task}/{view}]  {len(stem_map)} files")
            for old_stem in sorted(stem_map, key=lambda s: _extract_id(s) or -1):
                new_stem = stem_map[old_stem]
                print(f"    {old_stem:>18}  ->  {new_stem}")
                plan.append((vdir / f"{old_stem}.nii.gz", dest_root / task / view / f"{new_stem}.nii.gz"))
        # task-level JSON, keyed by SAX stems
        jname = TASK_JSON.get(task)
        jsrc = task_dir / jname if jname else None
        if jsrc and jsrc.is_file():
            data, warns = _remap_json(jsrc, sax_stem_map, sax_id_map)
            all_warns += warns
            print(f"    {jname}: {len(data)} keys remapped")
            json_plan.append((dest_root / task / jname, data))
        print()

    if all_warns:
        print("WARNINGS:"); [print(w) for w in all_warns]; print()

    if not args.apply:
        print(f"DRY RUN — nothing written. {len(plan)} files + {len(json_plan)} JSONs would be created.")
        print("Re-run with --apply to write, after confirming --name-style against the website.")
        return 0

    if dest_root.exists():
        print(f"ERROR: dest already exists, refusing to overwrite: {dest_root}"); return 2
    for s, d in plan:
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
    for d, data in json_plan:
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text(json.dumps(data, indent=2))
    print(f"WROTE {len(plan)} files + {len(json_plan)} JSONs to {dest_root}")
    print("Zip the CONTENTS of that folder (task1_cine/ + task2_lge/ at the root of the zip).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
