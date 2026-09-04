#!/usr/bin/env bash
# ============================================================================
# scripts/run_pipeline_5fold.sh
#
# 5-fold driver for the CMR-MULTI pipeline (250 epochs/fold, set in config.yaml).
# Extends run_pipeline_fold0.sh with the remaining folds AND the stage-2 scar
# cascade (Dataset025) that was missing from the fold-0 run.
#
# Stages:
#   1. Train stage-1 models (7 datasets) for each requested fold.
#   2. Build Dataset025_LGE_SCAR_ROI (MYO-ROI crops + binary scar) from LGE SAX.
#   3. Plan + preprocess Dataset025.
#   4. Train the scar cascade (nnUNetTrainerCMRScar) for each requested fold.
#
# A fold is SKIPPED if its checkpoint_final.pth already exists, so this safely
# resumes (your completed fold 0 is skipped) and can be re-run after a crash.
# NOTE: an *interrupted* fold restarts from scratch (the wrapper doesn't pass
# --c), so run this inside tmux to avoid SSH-disconnect interruptions.
#
# Usage:  scripts/run_pipeline_5fold.sh                 # folds 0..4
#         scripts/run_pipeline_5fold.sh 1 2 3 4         # specific folds
# ============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"   # override: PYTHON=/path/to/venv/bin/python
RESULTS="${NNUNET_RESULTS:-$REPO/../nnunet/nnUNet_results}"
cd "$REPO"
mkdir -p logs

FOLDS=("$@"); [ ${#FOLDS[@]} -eq 0 ] && FOLDS=(0 1 2 3 4)

CINE=(Dataset011_CINE_SAX Dataset012_CINE_2CH Dataset013_CINE_4CH)
LGE=(Dataset021_LGE_SAX Dataset022_LGE_2CH Dataset023_LGE_4CH Dataset024_LGE_RAS)
SCAR_DS=Dataset025_LGE_SCAR_ROI

ts() { date '+%Y-%m-%d %H:%M:%S'; }

# done <dataset> <fold>  -> 0 if a final checkpoint already exists for that fold
done_fold() { compgen -G "$RESULTS/$1/*/fold_$2/checkpoint_final.pth" >/dev/null 2>&1; }

declare -A RESULT

# train_set <driver.py> <dataset> <trainer>
train_set() {
  local driver=$1 ds=$2 trainer=$3 fold
  for fold in "${FOLDS[@]}"; do
    if done_fold "$ds" "$fold"; then
      echo "[$(ts)] SKIP $ds fold $fold (checkpoint_final exists)"
      RESULT["$ds f$fold"]=DONE; continue
    fi
    echo "[$(ts)] === TRAIN $ds fold $fold ($trainer) ==="
    if "$PY" "$driver" train --dataset "$ds" --fold "$fold" --trainer "$trainer" \
         2>&1 | tee "logs/train_${ds}_f${fold}.log"; then
      RESULT["$ds f$fold"]=OK
    else
      RESULT["$ds f$fold"]=FAIL
    fi
  done
}

# ---- Stage 1: stage-1 models, all requested folds --------------------------
for ds in "${CINE[@]}"; do train_set task1_cine/train.py "$ds" nnUNetTrainerCMR;    done
for ds in "${LGE[@]}";  do train_set task2_lge/train.py  "$ds" nnUNetTrainerCMRLGE; done

# ---- Stage 2: build the scar cascade dataset (idempotent) ------------------
echo "[$(ts)] === BUILD $SCAR_DS (scar ROI crops) ==="
if "$PY" task2_lge/stage2_scar_cascade.py build 2>&1 | tee logs/build_scar_roi.log; then
  # ---- Stage 3: plan + preprocess Dataset025 ------------------------------
  echo "[$(ts)] === PLAN $SCAR_DS ==="
  "$PY" task2_lge/train.py plan --datasets "$SCAR_DS" 2>&1 | tee logs/plan_scar_roi.log
  # ---- Stage 4: train the scar cascade, all requested folds ---------------
  train_set task2_lge/train.py "$SCAR_DS" nnUNetTrainerCMRScar
else
  echo "[$(ts)] BUILD $SCAR_DS FAILED — skipping scar training."
fi

# ---- Summary ---------------------------------------------------------------
echo "[$(ts)] === SUMMARY ==="
for key in "${!RESULT[@]}"; do echo "  $key: ${RESULT[$key]}"; done | sort
echo "[$(ts)] pipeline finished."
