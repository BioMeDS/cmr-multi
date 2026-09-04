#!/usr/bin/env python3
# ============================================================================
# scripts/verify_integrity.py
#
# Purpose:
#   Run nnU-Net's dataset integrity verification on converted raw datasets.
#   Wrapped in a real module with a __main__ guard so nnU-Net's multiprocessing
#   (spawn) workers can re-import safely.
#
# Usage: python scripts/verify_integrity.py --datasets Dataset011_CINE_SAX ...
# ============================================================================
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.config import load_config, export_nnunet_env   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--np", type=int, default=1)
    args = ap.parse_args()

    cfg = load_config(args.config)
    export_nnunet_env(cfg)
    from nnunetv2.experiment_planning.verify_dataset_integrity import verify_dataset_integrity

    failed = []
    for ds in args.datasets:
        folder = str(cfg.nnunet_raw / ds)
        print(f"\n===== integrity: {ds} =====", flush=True)
        try:
            verify_dataset_integrity(folder, args.np)
            print(f"[PASS] {ds}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {ds}: {type(e).__name__}: {e}", flush=True)
            failed.append(ds)
    if failed:
        sys.exit(f"integrity failed: {failed}")


if __name__ == "__main__":
    main()
