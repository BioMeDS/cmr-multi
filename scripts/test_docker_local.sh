#!/usr/bin/env bash
# ============================================================================
# scripts/test_docker_local.sh — run the container on a few local cases and
# check the outputs + timing. Run this BEFORE pushing.
#
# Usage: scripts/test_docker_local.sh <INPUT_DIR> [OUTPUT_DIR] [IMAGE_TAG]
#   INPUT_DIR must mirror the training layout, e.g. a dir with
#   LGE_MULTI/SAX_TR/image/*.nii.gz (and/or CINE_MULTI/...).
# ============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
IN="${1:?need INPUT_DIR}"
OUT="${2:-/tmp/cmr_docker_out}"
IMAGE="${3:-cmr-multi:latest}"

mkdir -p "$OUT"; rm -rf "${OUT:?}/"*
echo ">> running $IMAGE on $IN ..."
START=$(date +%s)
docker run --rm --gpus all -v "$IN:/input:ro" -v "$OUT:/output" "$IMAGE"
RC=$?
ELAPSED=$(( $(date +%s) - START ))
echo ">> container exit=$RC, elapsed=${ELAPSED}s"
[ "$RC" -eq 0 ] || { echo "FAIL: non-zero exit"; exit 1; }

echo ">> checking outputs ..."
test -f "$OUT/task1_cine/ef_predictions.json"  || { echo "FAIL: task1_cine/ef_predictions.json missing"; exit 1; }
test -f "$OUT/task2_lge/mass_predictions.json" || { echo "FAIL: task2_lge/mass_predictions.json missing"; exit 1; }
NMASKS=$(find "$OUT" -name '*.nii.gz' | wc -l)
echo "   masks produced: $NMASKS"
[ "$NMASKS" -gt 0 ] || { echo "FAIL: no masks produced"; exit 1; }
echo "   ef_predictions.json:";   head -c 400 "$OUT/task1_cine/ef_predictions.json"; echo
echo "   mass_predictions.json:"; head -c 400 "$OUT/task2_lge/mass_predictions.json"; echo

# Optional: if a GT dir is given via CMR_GT, run evaluate.py for a sanity score.
if [ -n "${CMR_GT:-}" ]; then
  echo ">> evaluating vs GT ($CMR_GT) ..."
  "${PY:-$REPO/.venv/bin/python}" "$REPO/evaluate.py" \
    --dataset Dataset021_LGE_SAX --pred "$OUT/task2_lge/SAX" --gt "$CMR_GT" --out "$OUT/eval" || true
fi
echo ">> local test OK (elapsed ${ELAPSED}s; hard limit 3600s)."
