#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$PROJECT_DIR/configs/default.yaml"
LOGS="$PROJECT_DIR/logs"

mkdir -p "$LOGS"
source "$PROJECT_DIR/.venv/bin/activate"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Pipeline started | GPU=$CUDA_VISIBLE_DEVICES | Logs: $LOGS" | tee "$LOGS/pipeline.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] STEP 1/3 — Inspecting data..." | tee -a "$LOGS/pipeline.log"
python scripts/01_inspect_data.py --config "$CONFIG" 2>&1 | tee -a "$LOGS/pipeline.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] STEP 2/3 — Converting to nnU-Net format..." | tee -a "$LOGS/pipeline.log"
python scripts/02_convert_to_nnunet.py --config "$CONFIG" --make-splits 2>&1 | tee -a "$LOGS/pipeline.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] STEP 3/3 — Training all subproblems..." | tee -a "$LOGS/pipeline.log"
python scripts/03_train.py --config "$CONFIG" --all 2>&1 | tee -a "$LOGS/pipeline.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Pipeline complete." | tee -a "$LOGS/pipeline.log"
