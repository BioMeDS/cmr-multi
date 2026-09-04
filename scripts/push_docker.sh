#!/usr/bin/env bash
# ============================================================================
# scripts/push_docker.sh — tag + push the image to a registry.
#
# ONLY run after scripts/test_docker_local.sh passes cleanly. Pushing publishes
# the image (and the baked-in weights) to an external service.
#
# Usage: scripts/push_docker.sh <REGISTRY_USER/REPO:TAG> [LOCAL_IMAGE]
#   e.g.: scripts/push_docker.sh myteam/cmr-multi:latest cmr-multi:latest
# Requires `docker login` beforehand.
# ============================================================================
set -euo pipefail
REMOTE="${1:?need REGISTRY_USER/REPO:TAG}"
LOCAL="${2:-cmr-multi:latest}"

echo ">> tagging $LOCAL -> $REMOTE"
docker tag "$LOCAL" "$REMOTE"
echo ">> pushing $REMOTE (this publishes the image + weights)"
docker push "$REMOTE"
echo ">> pushed $REMOTE"
