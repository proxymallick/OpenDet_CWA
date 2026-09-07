#!/usr/bin/env bash
set -Eeuo pipefail

# Download VOC 2007/2012 and COCO 2017, then reproduce OpenDet2's VOC-COCO
# evaluation datasets with the official fixed split files.

ENV_NAME="${ODCWA_ENV_NAME:-opendet_cwa}"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
DATASET_ROOT="${REPO_ROOT}/datasets"
DOWNLOAD_ROOT="${ODCWA_DOWNLOAD_ROOT:-/workspace/odcwa-dataset-downloads}"
UPSTREAM_ROOT="${ODCWA_OPENDET2_ASSETS:-/workspace/opendet2-dataset-assets}"

log() {
    printf '\n[OD-CWA datasets] %s\n' "$*"
}

die() {
    printf '\n[OD-CWA datasets] ERROR: %s\n' "$*" >&2
    exit 1
}

download() {
    local url="$1"
    local target="$2"
    if [[ -f "${target}" ]]; then
        log "Using existing archive ${target}"
        return
    fi
    log "Downloading ${url}"
    curl -fL --retry 5 --retry-delay 5 --continue-at - \
        --output "${target}" "${url}"
}

command -v conda >/dev/null 2>&1 || die "conda was not found"
# shellcheck disable=SC1090
source "$(conda info --base)/etc/profile.d/conda.sh"
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
set +u
conda activate "${ENV_NAME}" || die \
    "environment ${ENV_NAME} is missing; run tools/vastai/run_4x3060.sh setup first"
set -u

if command -v apt-get >/dev/null 2>&1; then
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y curl git unzip
fi
python -m pip install pycocotools tqdm

mkdir -p "${DATASET_ROOT}" "${DOWNLOAD_ROOT}"

available_kb="$(df -Pk "${DATASET_ROOT}" | awk 'NR == 2 {print $4}')"
required_kb=$((70 * 1024 * 1024))
if (( available_kb < required_kb )); then
    die "at least 70 GiB free is recommended; only $((available_kb / 1024 / 1024)) GiB is available"
fi

download \
    "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar" \
    "${DOWNLOAD_ROOT}/VOCtrainval_06-Nov-2007.tar"
download \
    "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar" \
    "${DOWNLOAD_ROOT}/VOCtest_06-Nov-2007.tar"
download \
    "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar" \
    "${DOWNLOAD_ROOT}/VOCtrainval_11-May-2012.tar"

if [[ ! -d "${DATASET_ROOT}/VOC2007" || ! -d "${DATASET_ROOT}/VOC2012" ]]; then
    voc_stage="${DATASET_ROOT}/.voc-stage"
    mkdir -p "${voc_stage}"
    tar -xf "${DOWNLOAD_ROOT}/VOCtrainval_06-Nov-2007.tar" -C "${voc_stage}"
    tar -xf "${DOWNLOAD_ROOT}/VOCtest_06-Nov-2007.tar" -C "${voc_stage}"
    tar -xf "${DOWNLOAD_ROOT}/VOCtrainval_11-May-2012.tar" -C "${voc_stage}"
    [[ -d "${DATASET_ROOT}/VOC2007" ]] || \
        mv "${voc_stage}/VOCdevkit/VOC2007" "${DATASET_ROOT}/VOC2007"
    [[ -d "${DATASET_ROOT}/VOC2012" ]] || \
        mv "${voc_stage}/VOCdevkit/VOC2012" "${DATASET_ROOT}/VOC2012"
fi

download \
    "http://images.cocodataset.org/zips/train2017.zip" \
    "${DOWNLOAD_ROOT}/train2017.zip"
download \
    "http://images.cocodataset.org/zips/val2017.zip" \
    "${DOWNLOAD_ROOT}/val2017.zip"
download \
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip" \
    "${DOWNLOAD_ROOT}/annotations_trainval2017.zip"

mkdir -p "${DATASET_ROOT}/coco"
[[ -d "${DATASET_ROOT}/coco/train2017" ]] || \
    unzip -q "${DOWNLOAD_ROOT}/train2017.zip" -d "${DATASET_ROOT}/coco"
[[ -d "${DATASET_ROOT}/coco/val2017" ]] || \
    unzip -q "${DOWNLOAD_ROOT}/val2017.zip" -d "${DATASET_ROOT}/coco"
[[ -f "${DATASET_ROOT}/coco/annotations/instances_train2017.json" ]] || \
    unzip -q "${DOWNLOAD_ROOT}/annotations_trainval2017.zip" -d "${DATASET_ROOT}/coco"

if [[ ! -d "${UPSTREAM_ROOT}/.git" ]]; then
    log "Downloading the official OpenDet2 dataset utilities and fixed splits"
    git clone --depth 1 https://github.com/csuhan/opendet2.git "${UPSTREAM_ROOT}"
else
    git -C "${UPSTREAM_ROOT}" pull --ff-only
fi

mkdir -p "${DATASET_ROOT}/opendet2_utils" "${DATASET_ROOT}/voc_coco_ann"
cp -a "${UPSTREAM_ROOT}/datasets/opendet2_utils/." \
    "${DATASET_ROOT}/opendet2_utils/"
cp -a "${UPSTREAM_ROOT}/datasets/voc_coco_ann/." \
    "${DATASET_ROOT}/voc_coco_ann/"

log "Building VOC-COCO XML annotations and evaluation splits"
cd "${REPO_ROOT}"
bash datasets/opendet2_utils/prepare_openset_voc_coco.sh
cp -a datasets/voc_coco_ann/. datasets/voc_coco/

log "Verifying the expected dataset files"
for required in \
    datasets/VOC2007/ImageSets/Main/train.txt \
    datasets/VOC2007/ImageSets/Main/test.txt \
    datasets/VOC2012/ImageSets/Main/trainval.txt \
    datasets/coco/annotations/instances_train2017.json \
    datasets/voc_coco/ImageSets/Main/voc_coco_20000_test.txt; do
    [[ -e "${required}" ]] || die "expected file was not created: ${required}"
done

log "Dataset preparation completed under ${DATASET_ROOT}"
log "Archives remain in ${DOWNLOAD_ROOT}; remove them after verification if disk space is needed"
