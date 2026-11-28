#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${ROOT_DIR}/weights/groundingdino_swint_ogc.pth"
URL="https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"

mkdir -p "${ROOT_DIR}/weights"
if [ ! -f "${TARGET}" ]; then
    wget -q --show-progress "${URL}" -O "${TARGET}"
fi
echo "Weights ready at ${TARGET}"
