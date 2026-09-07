# Vast.ai: 4 x RTX 3060 runbook

This runbook targets an x86_64 Vast.ai instance with four RTX 3060 GPUs
(12 GiB each). It creates a Python 3.8 environment containing PyTorch 2.0.1,
CUDA 11.7, and the pinned Detectron2 revision used by this repository.

The public GitHub repository does not yet contain the uncommitted theory and
class-specific CWA work. Copy this local working tree from the Mac so the
instance receives the exact tested files.

## 1. Copy the repository

Copy the SSH port from the Vast.ai connection dialog and run this on the Mac:

```bash
cd /Users/prakashmallick/Documents
rsync -az --progress --partial \
  --exclude-from=OpenDet_CWA/tools/vastai/rsync-excludes.txt \
  -e "ssh -p <SSH_PORT>" \
  OpenDet_CWA/ root@<SSH_HOST>:/workspace/OpenDet_CWA/
```

Prepared datasets are not present in the local repository. They can be
downloaded and prepared on the instance after setup:

```bash
bash tools/vastai/download_datasets.sh
```

This downloads VOC 2007 train/validation and test, VOC 2012 train/validation,
COCO 2017 train/validation images and annotations, then applies OpenDet2's
official fixed open-set split files. Approximately 70 GiB of free space is
recommended. The completed layout is:

```text
/workspace/OpenDet_CWA/datasets/VOC2007/
/workspace/OpenDet_CWA/datasets/VOC2012/
/workspace/OpenDet_CWA/datasets/voc_coco/
```

If datasets live elsewhere, set `DETECTRON2_DATASETS` to their parent directory.

## 2. Bootstrap and verify

On the Vast.ai instance:

```bash
cd /workspace/OpenDet_CWA
bash tools/vastai/run_4x3060.sh setup
```

The command verifies four visible GPUs, CUDA 11.7 consistency, compiled
Detectron2 extensions, a Detectron2-v0.5-compatible NumPy release, and the
theory-validation tests. It is safe to rerun.
The bootstrap deliberately installs PyTorch from its official pip wheels rather
than Conda's legacy `torchtriton` archive, prefers `uv` for concurrent wheel
downloads when available, and retries transient failures.
CUDA compiler and development libraries come from NVIDIA's immutable 11.7.1
channel; this includes headers such as `cusparse.h` required to compile
Detectron2's CUDA extensions.

## 3. Dataset and CUDA training smoke test

```bash
bash tools/vastai/run_4x3060.sh preflight
bash tools/vastai/run_4x3060.sh smoke
```

The smoke mode runs 20 iterations using all four GPUs and writes to
`/workspace/odcwa-results/class-specific-smoke`.

## 4. Full class-specific Faster R-CNN run

```bash
bash tools/vastai/run_4x3060.sh train
```

For an unattended Vast.ai run, install the included Supervisor definition so
the process restarts from Detectron2's latest checkpoint after an unexpected
failure:

```bash
chmod +x tools/vastai/odcwa-training-wrapper.sh
cp tools/vastai/odcwa-training.conf /etc/supervisor/conf.d/
supervisorctl reread
supervisorctl update
supervisorctl start odcwa-training
tail -f /workspace/odcwa-results/full-training.log
```

The four-GPU schedule uses global batch 8, base LR 0.01, and 160,000
iterations. This preserves the original eight-GPU run's 1.28 million image
samples and scales its LR milestones from `(21000, 29000)` to
`(42000, 58000)`. Runs use seed `42` by default; set `ODCWA_SEED` to create a
documented repeat with another seed.

## 5. Extract and measure geometry

After training:

```bash
bash tools/vastai/run_4x3060.sh analyze
```

Optional arguments are `weights`, `run_name`, `known_dataset`, and
`unknown_dataset`, in that order:

```bash
bash tools/vastai/run_4x3060.sh analyze \
  /workspace/odcwa-results/faster-rcnn-class-specific/model_final.pth \
  faster_rcnn_class_specific \
  voc_2007_test \
  voc_coco_20000_test
```

Analysis uses one GPU and writes compact, GT-matched `known.pt`, `unknown.pt`,
and `geometry.json` under
`/workspace/odcwa-results/theory-validation/<run_name>/`. The compact dumps
exclude unmatched/background proposals and unused 1,024-dimensional RoI
features, keeping full-dataset extraction within ordinary RAM and disk limits.

## 6. Pre-registered superiority matrix

The conference-facing experiment is not a single favorable checkpoint. It is
a matched six-variant, three-seed matrix with an explicit primary comparison,
acceptance gate, and paired statistical rule:

```bash
bash tools/vastai/run_superiority.sh plan
bash tools/vastai/run_superiority.sh smoke
bash tools/vastai/run_superiority.sh matrix
```

The matrix compares the official OpenDet-style cosine head, spectral
normalization alone, the historical broadcast CWA control, corrected
class-specific CWA, centered class-specific CWA, and a lower-scale
class-specific CWA. Each run is fingerprinted by commit, config, seed, and
schedule. The queue stops on a corrupt or mismatched artifact instead of
overwriting it; valid interrupted runs resume from their last checkpoint.

For an unattended queue, use the isolated checkout expected by the Supervisor
file, then start it with:

```bash
cp tools/vastai/superiority-training.conf /etc/supervisor/conf.d/
supervisorctl reread
supervisorctl update
supervisorctl start odcwa-superiority
```
If unknown extraction must be resumed after a verified `known.pt` was written,
set `ODCWA_REUSE_KNOWN=1` to reuse it instead of repeating the known split.

## 6. Copy results back before destroying the instance

Run on the Mac:

```bash
rsync -az --progress --partial \
  -e "ssh -p <SSH_PORT>" \
  root@<SSH_HOST>:/workspace/odcwa-results/ \
  /Users/prakashmallick/Documents/OpenDet_CWA/vastai-results/
```

The listed Vast.ai instance has no persistent volume, so its local output is
lost when the instance is destroyed unless it is copied elsewhere first.
