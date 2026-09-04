#!/usr/bin/env bash
# ============================================================================
# scripts/build_docker.sh — export weights, then build + tag the image.
# Usage: scripts/build_docker.sh [IMAGE_TAG]   (default: cmr-multi:latest)
# Build context is the repo root; the Dockerfile is docker/Dockerfile.
# ============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${1:-cmr-multi:latest}"
PY="${PY:-$REPO/../.venv/bin/python}"

echo ">> exporting weights into docker/weights/ ..."
"$PY" "$REPO/scripts/export_weights.py"

if [ ! -d "$REPO/docker/weights/nnunet_results" ]; then
  echo "ERROR: no weights exported. Train the models first (task*/train.py)."; exit 1
fi

echo ">> building $IMAGE ..."
docker build -t "$IMAGE" -f "$REPO/docker/Dockerfile" "$REPO"
echo ">> built $IMAGE"
docker images "$IMAGE"
