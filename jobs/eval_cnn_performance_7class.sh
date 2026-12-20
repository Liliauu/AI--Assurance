#!/bin/bash -l
# ---------------------------------------------------------------------------
# Re-evaluate an EXISTING train_cnn_performance.py checkpoint (no retraining)
# with native + 7-class (AK+SCC -> AKIEC) macro-F1/balanced accuracy
# (scripts/eval_cnn_performance_7class.py). Inference-only over val -- minutes,
# not the hours a full retrain would take.
#
#   qsub jobs/eval_cnn_performance_7class.sh resnet50_320_seed42
#   qsub jobs/eval_cnn_performance_7class.sh resnet50_320_seed123
#   qsub jobs/eval_cnn_performance_7class.sh resnet50_320_seed2024
# ---------------------------------------------------------------------------
#$ -l gpu=1
#$ -pe smp 2
#$ -l mem=8G
#$ -l tmpfs=5G
#$ -l h_rt=0:20:00
#$ -N eval_cnn_perf_7class
#$ -cwd
#$ -o jobs/logs/
#$ -e jobs/logs/

set -euo pipefail

RUN_NAME="${1:?Usage: qsub jobs/eval_cnn_performance_7class.sh <run_name under outputs/cnn_performance/>}"

trap 'rc=$?; [[ $rc -ne 0 ]] && echo "=== JOB FAILED (exit $rc) run=$RUN_NAME job=${JOB_ID:-na} ===" >&2; exit $rc' EXIT

[[ -f scripts/eval_cnn_performance_7class.py ]] || {
  echo "working directory is $(pwd), which does not contain the eval script." >&2
  echo "Fix the '#\$ -wd' directive at the top of this script." >&2; exit 3; }

CHECKPOINT="outputs/cnn_performance/${RUN_NAME}/best.pt"
[[ -f "$CHECKPOINT" ]] || { echo "ERROR: $CHECKPOINT not found" >&2; exit 3; }

DATA_DIR="${DATA_DIR:-data/processed/isic2019/split_v6_fov}"
IMAGE_DIR="${IMAGE_DIR:-data/raw/isic2019/train_images/ISIC_2019_Training_Input}"
VAL_CSV="${DATA_DIR}/val.csv"
[[ -f "$VAL_CSV" ]] || { echo "missing split file: $VAL_CSV" >&2; exit 3; }
[[ -d "$IMAGE_DIR" ]] || { echo "missing image dir: $IMAGE_DIR" >&2; exit 3; }

OUT_TXT="outputs/cnn_performance/${RUN_NAME}/seven_class_reeval.txt"
[[ -f "$OUT_TXT" ]] && {
  echo "ERROR: $OUT_TXT already exists; move it aside to rerun" >&2; exit 6; }

module load python/miniconda3/24.3.0-0
set +u
source "${UCL_CONDA_PATH:-/shared/ucl/apps/miniconda/24.3.0-0}/etc/profile.d/conda.sh"
conda activate skinfair-gpu
set -u
[[ "${CONDA_DEFAULT_ENV:-}" == "skinfair-gpu" ]] || {
  echo "conda env is '${CONDA_DEFAULT_ENV:-<none>}', expected skinfair-gpu" >&2; exit 4; }

echo "=== run=$RUN_NAME job=${JOB_ID:-na} host=$(hostname) ==="
echo "    checkpoint=$CHECKPOINT  val=$VAL_CSV"
echo "    started $(date -Is)"

python3 scripts/eval_cnn_performance_7class.py \
    --checkpoint "$CHECKPOINT" \
    --val-csv "$VAL_CSV" \
    --image-dir "$IMAGE_DIR" \
    --batch-size 32 --num-workers 3 \
    | tee "$OUT_TXT"

echo "=== finished $(date -Is): $OUT_TXT ==="
