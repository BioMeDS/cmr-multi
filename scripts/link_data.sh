#!/usr/bin/env bash
# ============================================================================
# scripts/link_data.sh
#
# Purpose:
#   The CMR-MULTI data under Data/CMR-MULTI/ is stored as HuggingFace-style
#   symlinks into a repo-local `blobs/` content store. On a fresh checkout that
#   store is absent and every *.nii.gz / *.xlsx link is broken. This script
#   restores it by linking `blobs/` to the HuggingFace cache (or a path you set
#   via CMR_BLOBS), then verifies the links resolve.
#
# Usage:   scripts/link_data.sh            # auto-detect HF cache
#          CMR_BLOBS=/path/to/blobs scripts/link_data.sh
# ============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"

BLOBS="${CMR_BLOBS:-$HOME/.cache/huggingface/hub/datasets--TaipingQu--CMR-MULTI/blobs}"

if [ ! -d "$BLOBS" ]; then
  echo "ERROR: blob store not found at: $BLOBS"
  echo "Set CMR_BLOBS to your blobs dir, or download the dataset:"
  echo "  huggingface-cli download TaipingQu/CMR-MULTI --repo-type dataset"
  exit 1
fi

ln -sfn "$BLOBS" "$REPO/blobs"
echo "linked $REPO/blobs -> $BLOBS"

# Verify a sample of links resolve.
missing=0; total=0
while IFS= read -r f; do
  total=$((total+1)); [ -e "$f" ] || missing=$((missing+1))
done < <(find "$REPO/Data/CMR-MULTI" -name '*.nii.gz' 2>/dev/null | head -50)
echo "checked $total sample links; broken=$missing"
[ "$missing" -eq 0 ] || { echo "WARNING: some links still broken"; exit 1; }
echo "OK: data is readable."
