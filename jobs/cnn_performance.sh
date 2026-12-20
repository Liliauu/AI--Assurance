#!/bin/bash -l
# ---------------------------------------------------------------------------
# Myriad (SGE) job: train the ResNet-50/320 baseline (train_cnn_performance.py)
# on the project's MAIN lesion-grouped split (split_v6_fov) -- this is the
# checkpoint jobs/train_cnn_vig_hybrid.sh's --init-from expects at
# outputs/cnn_performance/resnet50_320_seed<N>/best.pt.
#
#   qsub -N cnn_perf_s42 jobs/cnn_performance.sh 42
#
# NOT the random-split control (jobs/train_cnn_random_split.sh) -- that is a
# deliberately separate experimental condition (see its own header comment).
# This script also now logs a secondary 7-class (AK+SCC -> AKIEC) view and
# writes best_7class.pt alongside best.pt (see evaluate_uq.py's
# build_merged_label_mapping/SEVEN_CLASS_MERGE_MAP) -- native best.pt
# selection is completely unaffected.
#
# NOT SUBMITTED BY THIS FILE. This script only exists so the exact command
# is ready; qsub is invoked separately, by hand, once the run is approved.
# ---------------------------------------------------------------------------

#$ -l gpu=1
#$ -pe smp 4
#$ -l mem=16G
#$ -l tmpfs=10G
#$ -l h_rt=6:00:00
#$ -N cnn_performance
# -wd must be a LITERAL path -- SGE does not expand $USER/$VAR here.
#$ -cwd
# The -o/-e directory must exist before submission; SGE will not create it.
#   mkdir -p jobs/logs
#$ -o jobs/logs/
#$ -e jobs/logs/

set -euo pipefail

SEED="${1:?Usage: qsub jobs/cnn_performance.sh <seed>}"
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "seed must be an integer, got '$SEED'" >&2; exit 2; }

trap 'rc=$?; [[ $rc -ne 0 ]] && echo "=== JOB FAILED (exit $rc) seed=$SEED job=${JOB_ID:-na} ===" >&2; exit $rc' EXIT

[[ -f train_cnn_performance.py ]] || {
  echo "working directory is $(pwd), which does not contain train_cnn_performance.py." >&2
  echo "Fix the '#\$ -wd' directive at the top of this script." >&2; exit 3; }

# Relative to the -wd above. Override at submit time without editing this
# file:  qsub -v DATA_DIR=/some/other/split,IMAGE_DIR=/some/images ...
DATA_DIR="${DATA_DIR:-data/processed/isic2019/split_v6_fov}"
IMAGE_DIR="${IMAGE_DIR:-data/raw/isic2019/train_images/ISIC_2019_Training_Input}"
TRAIN_CSV="${DATA_DIR}/train.csv"
VAL_CSV="${DATA_DIR}/val.csv"
for f in "$TRAIN_CSV" "$VAL_CSV"; do
  [[ -f "$f" ]] || { echo "missing split file: $f" >&2; exit 3; }
done
[[ -d "$IMAGE_DIR" ]] || { echo "missing image dir: $IMAGE_DIR" >&2; exit 3; }

OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/cnn_performance}"
RUN_NAME="${RUN_NAME:-resnet50_320_seed${SEED}}"
OUT="${OUTPUT_ROOT}/${RUN_NAME}"
[[ -f "${OUT}/best.pt" ]] && {
  echo "ERROR: ${OUT}/best.pt already exists; set RUN_NAME=... to use a fresh directory, " \
       "or move the old one aside" >&2
  exit 6; }

if ! ls ~/.cache/torch/hub/checkpoints/resnet50-*.pth >/dev/null 2>&1; then
  echo "ERROR: torchvision ResNet-50 weights are not cached, and compute" >&2
  echo "nodes cannot reach the internet. On the login node, run:" >&2
  echo "  python3 -c \"from torchvision import models; models.resnet50(weights='DEFAULT')\"" >&2
  exit 5
fi

module load python/miniconda3/24.3.0-0
set +u
source "${UCL_CONDA_PATH:-/shared/ucl/apps/miniconda/24.3.0-0}/etc/profile.d/conda.sh"
conda activate skinfair-gpu
set -u
[[ "${CONDA_DEFAULT_ENV:-}" == "skinfair-gpu" ]] || {
  echo "conda env is '${CONDA_DEFAULT_ENV:-<none>}', expected skinfair-gpu" >&2; exit 4; }
echo "python: $(which python3)"

echo "=== cnn baseline, split_v6_fov, seed=$SEED job=${JOB_ID:-na} host=$(hostname) ==="
echo "    train $TRAIN_CSV"
echo "    val   $VAL_CSV"
echo "    out   $OUT"
nvidia-smi

python3 train_cnn_performance.py \
  --metadata-csv "$TRAIN_CSV" \
  --val-csv "$VAL_CSV" \
  --image-dir "$IMAGE_DIR" \
  --image-id-col image --label-col label \
  --output-root "$OUTPUT_ROOT" --run-name "$RUN_NAME" \
  --batch-size 16 \
  --num-workers 3 \
  --seed "$SEED"

echo "=== finished $(date -Is): ${OUT}/best.pt ==="
ls -la "$OUT"
