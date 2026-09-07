#!/usr/bin/env bash
set -Eeuo pipefail

# Bootstrap and run the paper-faithful OD-CWA ablation on a Vast.ai host with
# 4 x RTX 3060 (12 GiB each). The original 8-GPU/global-batch-16 schedule is
# converted to global batch 8 and twice as many iterations, preserving the
# total number of image samples and the LR milestone positions.

MODE="${1:-setup}"
if [[ $# -gt 0 ]]; then
    shift
fi

ENV_NAME="${ODCWA_ENV_NAME:-opendet_cwa}"
GPU_COUNT="${ODCWA_GPU_COUNT:-4}"
RUN_SEED="${ODCWA_SEED:-42}"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
DATASET_ROOT="${DETECTRON2_DATASETS:-${REPO_ROOT}/datasets}"
OUTPUT_ROOT="${ODCWA_OUTPUT_ROOT:-/workspace/odcwa-results}"
CONFIG="${ODCWA_CONFIG:-${REPO_ROOT}/configs/faster_rcnn_R_50_FPN_3x_opendet_class_specific.yaml}"
RUN_NAME="${ODCWA_RUN_NAME:-}"
DETECTRON2_COMMIT="5aeb252b194b93dc2879b4ac34bc51a31b5aee13"
CUDA_CHANNEL="nvidia/label/cuda-11.7.1"

log() {
    printf '\n[OD-CWA] %s\n' "$*"
}

die() {
    printf '\n[OD-CWA] ERROR: %s\n' "$*" >&2
    exit 1
}

retry() {
    local attempt=1
    local max_attempts=4
    local delay_seconds=10
    until "$@"; do
        if (( attempt >= max_attempts )); then
            die "command failed after ${max_attempts} attempts: $*"
        fi
        log "Command failed (attempt ${attempt}/${max_attempts}); retrying in ${delay_seconds}s"
        sleep "${delay_seconds}"
        attempt=$((attempt + 1))
        delay_seconds=$((delay_seconds * 2))
    done
}

install_detectron2() {
    local build_log="${ODCWA_DETECTRON2_BUILD_LOG:-/workspace/detectron2-build.log}"
    local max_jobs="${ODCWA_BUILD_JOBS:-4}"

    log "Building Detectron2 with ${max_jobs} parallel jobs; log=${build_log}"
    "${CXX:-c++}" --version | head -n 1
    if ! env \
            FORCE_CUDA=1 \
            MAX_JOBS="${max_jobs}" \
            CMAKE_BUILD_PARALLEL_LEVEL="${max_jobs}" \
            python -m pip install \
                --retries 10 --timeout 120 \
                --no-build-isolation --no-cache-dir -v \
                "detectron2 @ git+https://github.com/facebookresearch/detectron2.git@${DETECTRON2_COMMIT}" \
            2>&1 | tee "${build_log}"; then
        log "Compiler diagnostics from the failed build"
        grep -nE "fatal error:|error:|unsupported GNU|Killed|FAILED:" \
            "${build_log}" | tail -n 40 || true
        die "Detectron2 compilation failed; full log: ${build_log}"
    fi
}

fast_install() {
    if command -v uv >/dev/null 2>&1; then
        UV_HTTP_TIMEOUT=300 \
        UV_CONCURRENT_DOWNLOADS=16 \
        UV_CACHE_DIR="${ODCWA_UV_CACHE_DIR:-/workspace/.uv-cache}" \
            uv pip install --python "${CONDA_PREFIX}/bin/python" "$@"
    else
        python -m pip install --retries 10 --timeout 120 "$@"
    fi
}

cuda_development_headers_present() {
    local prefix="$1"
    local header
    for header in cusparse.h cublas_v2.h cusolverDn.h; do
        [[ -f "${prefix}/include/${header}" ]] || return 1
    done
}

load_conda() {
    local conda_exe
    conda_exe="$(command -v conda || true)"
    [[ -n "${conda_exe}" ]] || die "conda was not found in PATH"
    # shellcheck disable=SC1090
    source "$(conda info --base)/etc/profile.d/conda.sh"
}

activate_environment() {
    local environment_prefix
    load_conda
    if ! conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
        log "Creating the minimal Python 3.8 environment ${ENV_NAME}"
        retry conda create -n "${ENV_NAME}" python=3.8 pip -y
    fi

    # Keep PyTorch out of the Conda solve: the legacy pytorch channel's
    # torchtriton archive is prone to HTTP 000 failures on transient hosts.
    # Use NVIDIA's immutable 11.7.1 label and exact component versions. The
    # unlabelled cuda-toolkit=11.7 meta-package has permissive dependencies and
    # can otherwise resolve to a newer nvcc (observed as 13.3 on Vast.ai).
    environment_prefix="$(conda run -n "${ENV_NAME}" python -c \
        'import sys; print(sys.prefix)')"
    if ! conda run -n "${ENV_NAME}" nvcc --version 2>/dev/null | \
            grep -q "release 11.7" || \
            ! cuda_development_headers_present "${environment_prefix}"; then
        log "Installing the exactly pinned CUDA 11.7 compiler and development libraries"
        retry conda install -n "${ENV_NAME}" -y \
            -c "${CUDA_CHANNEL}" \
            cuda-nvcc=11.7.99 \
            cuda-cudart-dev=11.7.99 \
            cuda-driver-dev=11.7.99 \
            cuda-cccl=11.7.91 \
            cuda-libraries-dev=11.7.1 \
            libcublas-dev=11.10.3.66 \
            libcusparse-dev=11.7.4.91 \
            libcusolver-dev=11.4.0.1
    fi

    # NVIDIA's CUDA activation/deactivation hooks read optional variables such
    # as CUDAARCHS_BACKUP before defining them. Conda may deactivate the current
    # environment even when activating the same named environment, so suspend
    # nounset for the entire hook execution rather than chasing individual
    # private variables.
    export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
    export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
    set +u
    conda activate "${ENV_NAME}"
    set -u
    export CUDA_HOME="${CONDA_PREFIX}"
    export PATH="${CUDA_HOME}/bin:${PATH}"
    export TORCH_CUDA_ARCH_LIST="8.6"
    export DETECTRON2_DATASETS="${DATASET_ROOT}"
    cuda_development_headers_present "${CUDA_HOME}" || \
        die "CUDA 11.7 development headers are incomplete under ${CUDA_HOME}/include"

    if ! python - <<'PY' >/dev/null 2>&1
import torch
import torchvision
raise SystemExit(not (
    torch.__version__.startswith("2.0.1")
    and torchvision.__version__.startswith("0.15.2")
    and torch.version.cuda == "11.7"
))
PY
    then
        log "Installing official PyTorch 2.0.1 CUDA 11.7 wheels"
        retry fast_install torch==2.0.1 torchvision==0.15.2
    fi
}

verify_cuda() {
    log "Verifying the CUDA/PyTorch/GPU contract"
    python - <<PY
import sys
import numpy as np
import torch

expected_gpus = int("${GPU_COUNT}")
print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("Visible GPUs:", torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(index)
    print(index, props.name, f"{props.total_memory / 2**30:.1f} GiB")

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA")
if torch.version.cuda != "11.7":
    raise SystemExit(f"Expected PyTorch CUDA 11.7, got {torch.version.cuda}")
numpy_version = tuple(int(part) for part in np.__version__.split(".")[:2])
if numpy_version >= (1, 24):
    raise SystemExit(
        f"Detectron2 v0.5 requires NumPy < 1.24 because it uses np.str; got {np.__version__}"
    )
if torch.cuda.device_count() < expected_gpus:
    raise SystemExit(
        f"Expected at least {expected_gpus} GPUs, got {torch.cuda.device_count()}"
    )
PY

    nvcc --version | tail -n 1
    nvcc --version | grep -q "release 11.7" || \
        die "nvcc is not CUDA 11.7; check CUDA_HOME=${CUDA_HOME}"
}

setup_environment() {
    activate_environment

    if command -v apt-get >/dev/null 2>&1; then
        log "Installing system build tools"
        apt-get update
        DEBIAN_FRONTEND=noninteractive apt-get install -y \
            build-essential git ninja-build
        if apt-cache show gcc-11 >/dev/null 2>&1 && \
                apt-cache show g++-11 >/dev/null 2>&1; then
            DEBIAN_FRONTEND=noninteractive apt-get install -y gcc-11 g++-11
            export CC=/usr/bin/gcc-11
            export CXX=/usr/bin/g++-11
            export CUDAHOSTCXX=/usr/bin/g++-11
        fi
    fi

    log "Installing Python dependencies"
    retry python -m pip install --retries 10 --timeout 120 "pip==25.0.1"
    retry fast_install \
        numpy==1.23.5 \
        ninja \
        geomloss==0.3.1 \
        pillow==9.4.0 \
        opencv-python \
        timm \
        pytest

    if ! python -c 'from detectron2 import _C' >/dev/null 2>&1; then
        install_detectron2
    fi

    log "Installing the transferred OpenDet_CWA repository"
    python -m pip install -e "${REPO_ROOT}"
    verify_cuda

    log "Running CPU-safe mathematical and pipeline tests"
    (cd "${REPO_ROOT}" && python -m pytest tests/test_theory_validation.py -q)

    log "Setup passed"
}

check_datasets() {
    local missing=0
    local required
    for required in VOC2007 VOC2012 voc_coco; do
        if [[ ! -d "${DATASET_ROOT}/${required}" ]]; then
            printf '[OD-CWA] Missing dataset directory: %s\n' \
                "${DATASET_ROOT}/${required}" >&2
            missing=1
        fi
    done
    [[ "${missing}" -eq 0 ]] || die \
        "datasets are incomplete; copy prepared VOC2007, VOC2012, and voc_coco into ${DATASET_ROOT}"

    log "Dataset directories found under ${DATASET_ROOT}"
}

run_training() {
    local kind="$1"
    local output_dir max_iter steps warmup
    local -a extra_opts=()

    check_datasets
    mkdir -p "${OUTPUT_ROOT}"

    if [[ "${kind}" == "smoke" ]]; then
        output_dir="${OUTPUT_ROOT}/${RUN_NAME:-class-specific-smoke}"
        max_iter="${ODCWA_MAX_ITER:-20}"
        steps="(1000000, 1000001)"
        warmup=5
        # DefaultTrainer evaluates every configured test split after training,
        # even when TEST.EVAL_PERIOD is zero. Smoke mode validates construction,
        # gradients, metrics, and checkpoint structure; full evaluation belongs
        # to the accepted 160k runs and would add minutes to every 20-step probe.
        extra_opts=(DATASETS.TEST '()')
    else
        output_dir="${OUTPUT_ROOT}/${RUN_NAME:-faster-rcnn-class-specific}"
        max_iter="${ODCWA_MAX_ITER:-160000}"
        steps="${ODCWA_STEPS:-(42000, 58000)}"
        warmup="${ODCWA_WARMUP_ITERS:-200}"
    fi

    log "Starting ${kind} run on ${GPU_COUNT} GPUs; output=${output_dir}"
    cd "${REPO_ROOT}"
    python tools/train_net.py \
        --num-gpus "${GPU_COUNT}" \
        --config-file "${CONFIG}" \
        --resume \
        SOLVER.IMS_PER_BATCH 8 \
        SOLVER.BASE_LR 0.01 \
        SOLVER.MAX_ITER "${max_iter}" \
        SOLVER.STEPS "${steps}" \
        SOLVER.WARMUP_ITERS "${warmup}" \
        SOLVER.CHECKPOINT_PERIOD "${ODCWA_CHECKPOINT_PERIOD:-20000}" \
        DATALOADER.NUM_WORKERS 2 \
        SEED "${RUN_SEED}" \
        OUTPUT_DIR "${output_dir}" \
        "${extra_opts[@]}"

    log "${kind} run completed; results are in ${output_dir}"
}

run_analysis() {
    local weights="${1:-${OUTPUT_ROOT}/faster-rcnn-class-specific/model_final.pth}"
    local run_name="${2:-faster_rcnn_class_specific}"
    local known_dataset="${3:-voc_2007_test}"
    local unknown_dataset="${4:-voc_coco_20000_test}"
    local analysis_dir="${OUTPUT_ROOT}/theory-validation/${run_name}"

    check_datasets
    [[ -f "${weights}" ]] || die "checkpoint not found: ${weights}"
    mkdir -p "${analysis_dir}"

    if [[ "${ODCWA_REUSE_KNOWN:-0}" == "1" && -f "${analysis_dir}/known.pt" ]]; then
        log "Reusing existing known proposal dump ${analysis_dir}/known.pt"
    else
        log "Extracting known proposal features from ${known_dataset}"
        CUDA_VISIBLE_DEVICES=0 python "${REPO_ROOT}/tools/theory_validation/extract_features.py" \
            --config-file "${CONFIG}" \
            --weights "${weights}" \
            --dataset "${known_dataset}" \
            --source known \
            --geometry-only \
            --num-classes 20 \
            --out "${analysis_dir}/known.pt"
    fi

    log "Extracting unknown proposal features from ${unknown_dataset}"
    CUDA_VISIBLE_DEVICES=0 python "${REPO_ROOT}/tools/theory_validation/extract_features.py" \
        --config-file "${CONFIG}" \
        --weights "${weights}" \
        --dataset "${unknown_dataset}" \
        --source unknown \
        --geometry-only \
        --num-classes 20 \
        --out "${analysis_dir}/unknown.pt"

    log "Measuring checkpoint geometry"
    python "${REPO_ROOT}/tools/theory_validation/measure_geometry.py" \
        --known "${analysis_dir}/known.pt" \
        --unknown "${analysis_dir}/unknown.pt" \
        --out "${analysis_dir}/geometry.json"

    log "Analysis completed; results are in ${analysis_dir}"
}

case "${MODE}" in
    setup)
        setup_environment
        ;;
    preflight)
        setup_environment
        check_datasets
        ;;
    smoke)
        if [[ "${ODCWA_SKIP_SETUP:-0}" == "1" ]]; then
            activate_environment
            verify_cuda
        else
            setup_environment
        fi
        run_training smoke
        ;;
    train)
        if [[ "${ODCWA_SKIP_SETUP:-0}" == "1" ]]; then
            activate_environment
            verify_cuda
        else
            setup_environment
        fi
        run_training full
        ;;
    analyze)
        if [[ "${ODCWA_SKIP_SETUP:-0}" == "1" ]]; then
            activate_environment
            verify_cuda
        else
            setup_environment
        fi
        run_analysis "$@"
        ;;
    *)
        die "usage: $0 {setup|preflight|smoke|train|analyze [weights [name [known_dataset [unknown_dataset]]]]}"
        ;;
esac
