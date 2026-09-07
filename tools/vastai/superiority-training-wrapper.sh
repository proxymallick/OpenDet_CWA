#!/usr/bin/env bash
set -Eeuo pipefail
export PATH="/opt/miniforge3/bin:${PATH}"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
export DETECTRON2_DATASETS="${DETECTRON2_DATASETS:-/workspace/OpenDet_CWA/datasets}"
mkdir -p /workspace/odcwa-results/superiority

# The wrapper resumes the exact fingerprinted output directory after an
# interruption. A rejected artifact stops the matrix for inspection; it is not
# automatically replaced or selectively omitted.
bash "${REPO_ROOT}/tools/vastai/run_superiority.sh" matrix 2>&1 | \
  tee -a /workspace/odcwa-results/superiority/matrix-training.log
