#!/usr/bin/env bash
set -Eeuo pipefail

MODE="${1:-plan}"
if [[ $# -gt 0 ]]; then shift; fi

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
MATRIX="${REPO_ROOT}/configs/experiments/superiority_matrix.json"
OUTPUT_ROOT="${ODCWA_OUTPUT_ROOT:-/workspace/odcwa-results}"
RESULT_ROOT="${OUTPUT_ROOT}/superiority"
PYTHON_BIN="${ODCWA_PYTHON:-/venv/opendet_cwa/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="python"
fi

variant_field() {
    local variant="$1" field="$2"
    "${PYTHON_BIN}" -c \
      'import json,sys; print(json.load(open(sys.argv[1]))["variants"][sys.argv[2]][sys.argv[3]])' \
      "${MATRIX}" "${variant}" "${field}"
}

matrix_list() {
    "${PYTHON_BIN}" -c \
      'import json,sys; m=json.load(open(sys.argv[1])); print("\n".join(f"{v} {s}" for s in m["seeds"] for v in m["variants"]))' \
      "${MATRIX}"
}

is_skipped() {
    local pair="$1" entry
    IFS=',' read -ra entries <<< "${ODCWA_SKIP_RUNS:-}"
    for entry in "${entries[@]}"; do [[ "${entry}" == "${pair}" ]] && return 0; done
    return 1
}

validate_run() {
    local variant="$1" seed="$2" output_dir="$3"
    "${PYTHON_BIN}" "${REPO_ROOT}/tools/superiority/experiment.py" validate \
      --root "${REPO_ROOT}" --variant "${variant}" --seed "${seed}" \
      --output-dir "${output_dir}"
}

run_one() {
    local variant="$1" seed="$2" config output_dir
    config="${REPO_ROOT}/$(variant_field "${variant}" config)"
    output_dir="${RESULT_ROOT}/${variant}/seed_${seed}"

    if [[ -f "${output_dir}/artifact_validation.json" ]] && \
       validate_run "${variant}" "${seed}" "${output_dir}" >/dev/null 2>&1; then
        printf '[superiority] ACCEPT already exists; skipping %s seed %s\n' "${variant}" "${seed}"
        return
    fi

    "${PYTHON_BIN}" "${REPO_ROOT}/tools/superiority/experiment.py" init \
      --root "${REPO_ROOT}" --variant "${variant}" --seed "${seed}" \
      --output-dir "${output_dir}"

    printf '[superiority] training %s seed %s -> %s\n' "${variant}" "${seed}" "${output_dir}"
    ODCWA_CONFIG="${config}" \
    ODCWA_RUN_NAME="superiority/${variant}/seed_${seed}" \
    ODCWA_SEED="${seed}" \
    ODCWA_MAX_ITER=160000 \
    ODCWA_STEPS='(42000, 58000)' \
    ODCWA_CHECKPOINT_PERIOD=20000 \
    ODCWA_SKIP_SETUP=1 \
      bash "${REPO_ROOT}/tools/vastai/run_4x3060.sh" train

    validate_run "${variant}" "${seed}" "${output_dir}"

    if [[ "${ODCWA_ANALYZE_AFTER:-1}" == "1" ]]; then
        ODCWA_CONFIG="${config}" ODCWA_SKIP_SETUP=1 \
          bash "${REPO_ROOT}/tools/vastai/run_4x3060.sh" analyze \
          "${output_dir}/model_final.pth" \
          "superiority/${variant}/seed_${seed}" \
          voc_2007_test voc_coco_20000_test
        [[ -s "${OUTPUT_ROOT}/theory-validation/superiority/${variant}/seed_${seed}/geometry.json" ]] || {
            printf '[superiority] analysis artifact missing for %s seed %s\n' "${variant}" "${seed}" >&2
            exit 3
        }
    fi
}

case "${MODE}" in
  plan)
    printf 'variant seed role\n'
    while read -r variant seed; do
      printf '%s %s %s\n' "${variant}" "${seed}" "$(variant_field "${variant}" role)"
    done < <(matrix_list)
    ;;
  smoke)
    # Every distinct classifier/loss construction gets a short four-GPU run.
    for variant in opendet sn_only broadcast_v5 class_specific_v5 centered_v5 class_specific_v2; do
      config="${REPO_ROOT}/$(variant_field "${variant}" config)"
      ODCWA_CONFIG="${config}" ODCWA_RUN_NAME="smoke-superiority/${variant}" \
      ODCWA_SEED=42 ODCWA_SKIP_SETUP=1 \
        bash "${REPO_ROOT}/tools/vastai/run_4x3060.sh" smoke
      "${PYTHON_BIN}" "${REPO_ROOT}/tools/superiority/experiment.py" smoke-validate \
        --root "${REPO_ROOT}" --variant "${variant}" \
        --output-dir "${OUTPUT_ROOT}/smoke-superiority/${variant}" --max-iter 20
    done
    ;;
  one)
    [[ $# -eq 2 ]] || { echo 'usage: run_superiority.sh one VARIANT SEED' >&2; exit 2; }
    run_one "$1" "$2"
    ;;
  matrix)
    while read -r variant seed; do
      if is_skipped "${variant}:${seed}"; then
        printf '[superiority] explicitly skipped %s seed %s\n' "${variant}" "${seed}"
      else
        run_one "${variant}" "${seed}"
      fi
    done < <(matrix_list)
    "${PYTHON_BIN}" "${REPO_ROOT}/tools/superiority/experiment.py" aggregate \
      --root "${REPO_ROOT}" --results "${RESULT_ROOT}" \
      --out "${RESULT_ROOT}/superiority_summary.json"
    ;;
  status)
    for validation in "${RESULT_ROOT}"/*/seed_*/artifact_validation.json; do
      [[ -e "${validation}" ]] || continue
      "${PYTHON_BIN}" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["variant"],d["seed"],d["status"])' "${validation}"
    done
    ;;
  aggregate)
    "${PYTHON_BIN}" "${REPO_ROOT}/tools/superiority/experiment.py" aggregate \
      --root "${REPO_ROOT}" --results "${RESULT_ROOT}" \
      --out "${RESULT_ROOT}/superiority_summary.json"
    ;;
  *)
    echo 'usage: run_superiority.sh {plan|smoke|one VARIANT SEED|matrix|status|aggregate}' >&2
    exit 2
    ;;
esac
