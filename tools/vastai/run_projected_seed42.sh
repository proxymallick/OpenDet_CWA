#!/usr/bin/env bash
# One follow-up outside the frozen 18-run matrix. Run in a prepared instance.
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
export ODCWA_CONFIG="$PWD/configs/experiments/faster_rcnn_projected_v5.yaml"
export ODCWA_OUTPUT_ROOT="${ODCWA_OUTPUT_ROOT:-/workspace/odcwa-results}"
export ODCWA_GPU_COUNT=4 ODCWA_SEED=42 ODCWA_WARMUP_ITERS=200
export ODCWA_CHECKPOINT_PERIOD=20000 ODCWA_STEPS='(42000, 58000)'
tag=followup/projected_v5/seed_42
# The shared runner uses --resume. Never adopt another experiment's checkpoints.
mkdir -p "$ODCWA_OUTPUT_ROOT/followup/projected_v5"
for dir in "$tag" "$tag-smoke"; do
    [[ ! -e "$ODCWA_OUTPUT_ROOT/$dir" ]] || { echo "Refusing to reuse $dir" >&2; exit 1; }
done
mkdir "$ODCWA_OUTPUT_ROOT/$tag"
git rev-parse HEAD > "$ODCWA_OUTPUT_ROOT/$tag/source_commit.txt"
bash tools/vastai/run_4x3060.sh preflight
export ODCWA_SKIP_SETUP=1
ODCWA_RUN_NAME="$tag-smoke" ODCWA_MAX_ITER=20 bash tools/vastai/run_4x3060.sh smoke
# Smoke artifact structure and fixed anchors match centered_v5; also verify
# the one property not present in that control's validator: projection enabled.
py="${ODCWA_PYTHON:-/venv/opendet_cwa/bin/python}"
"$py" - "$ODCWA_OUTPUT_ROOT/$tag-smoke/config.yaml" <<'PY'
import sys, yaml
with open(sys.argv[1]) as fp:
    cfg = yaml.safe_load(fp)
if not cfg["ANCHORLOSS"]["PROJECT_LOGITS"] or cfg["SEED"] != 42:
    raise SystemExit("Projected smoke configuration mismatch")
PY
"$py" tools/superiority/experiment.py smoke-validate --variant centered_v5 \
  --output-dir "$ODCWA_OUTPUT_ROOT/$tag-smoke" --max-iter 20
ODCWA_RUN_NAME="$tag" ODCWA_MAX_ITER=160000 bash tools/vastai/run_4x3060.sh train
