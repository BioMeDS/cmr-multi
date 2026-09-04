#!/usr/bin/env bash
# ============================================================================
# scripts/run_pipeline_fold0.sh
#
# Unattended driver for the CMR-MULTI pipeline (fold 0, all 7 primary datasets).
# Stages: ResEnc plan+preprocess (CPU) -> train fold 0 per dataset (GPU 4090).
#
# Designed to run inside tmux so it survives SSH disconnects. Each stage writes
# its own log under logs/; nnU-Net also auto-saves checkpoints/logs to
# nnUNet_results (see config.yaml). Training auto-resumes from checkpoint_latest
# if a run is interrupted — just re-run this script.
#
# Usage:  scripts/run_pipeline_fold0.sh
# ============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"   # override: PYTHON=/path/to/venv/bin/python
cd "$REPO"
mkdir -p logs

CINE=(Dataset011_CINE_SAX Dataset012_CINE_2CH Dataset013_CINE_4CH)
LGE=(Dataset021_LGE_SAX Dataset022_LGE_2CH Dataset023_LGE_4CH Dataset024_LGE_RAS)

ts() { date '+%Y-%m-%d %H:%M:%S'; }

# ---- Stage 1: plan + preprocess (must succeed before any training) ---------
echo "[$(ts)] === PLAN: CINE (Dataset011/012/013) ==="
if ! "$PY" task1_cine/train.py plan 2>&1 | tee logs/plan_cine.log; then
  echo "[$(ts)] PLAN CINE FAILED — aborting."; exit 1
fi

echo "[$(ts)] === PLAN: LGE (Dataset021/022/023/024) ==="
if ! "$PY" task2_lge/train.py plan 2>&1 | tee logs/plan_lge.log; then
  echo "[$(ts)] PLAN LGE FAILED — aborting."; exit 1
fi

# ---- Stage 2: train fold 0 (continue on per-dataset failure) ---------------
declare -A RESULT

for ds in "${CINE[@]}"; do
  echo "[$(ts)] === TRAIN $ds fold 0 ==="
  if "$PY" task1_cine/train.py train --dataset "$ds" --fold 0 2>&1 | tee "logs/train_${ds}_f0.log"; then
    RESULT[$ds]=OK
  else
    RESULT[$ds]=FAIL
  fi
done

for ds in "${LGE[@]}"; do
  echo "[$(ts)] === TRAIN $ds fold 0 ==="
  if "$PY" task2_lge/train.py train --dataset "$ds" --fold 0 2>&1 | tee "logs/train_${ds}_f0.log"; then
    RESULT[$ds]=OK
  else
    RESULT[$ds]=FAIL
  fi
done

# ---- Summary ---------------------------------------------------------------
echo "[$(ts)] === SUMMARY (fold 0) ==="
for ds in "${CINE[@]}" "${LGE[@]}"; do
  echo "  $ds: ${RESULT[$ds]:-SKIPPED}"
done
echo "[$(ts)] pipeline finished."
