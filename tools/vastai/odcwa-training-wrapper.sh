#!/usr/bin/env bash
set -Eeuo pipefail

# Supervisor entry point for the resumable four-GPU class-specific run.
# Non-interactive Vast.ai shells do not include Conda on PATH.
export PATH="/opt/miniforge3/bin:${PATH}"

cd /workspace/OpenDet_CWA
mkdir -p /workspace/odcwa-results

# run_4x3060.sh uses --resume. If Supervisor restarts this process after a
# failure, Detectron2 continues from OUTPUT_DIR/last_checkpoint.
bash tools/vastai/run_4x3060.sh train 2>&1 | \
    tee -a /workspace/odcwa-results/full-training.log
