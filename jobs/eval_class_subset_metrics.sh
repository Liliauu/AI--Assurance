#!/bin/bash -l
# ---------------------------------------------------------------------------
# Macro-F1 / balanced accuracy restricted to a chosen class subset (e.g.
# SCC/AK/NV) for a models/cnn_vig_hybrid.py checkpoint
# (scripts/eval_class_subset_metrics.py). Inference-only over a full
# val/test split (thousands of images at 320px) -- too much for the login
# node, needs a real GPU job even though there is no training here.
#
#   qsub jobs/eval_class_subset_metrics.sh cnn_vig_raw_residual_seed42
#   qsub jobs/eval_class_subset_metrics.sh cnn_vig_raw_residual_seed42 SCC,AK,NV val
#   qsub jobs/eval_class_subset_metrics.sh cnn_vig_soft_residual_seed42 MEL,NV,BCC test
# ---------------------------------------------------------------------------
#$ -l gpu=1
#$ -pe smp 2
#$ -l mem=8G
#$ -l tmpfs=5G
#$ -l h_rt=0:30:00
#$ -N eval_class_subset
#$ -cwd
#$ -o jobs/logs/
#$ -e jobs/logs/

set -euo pipefail

RUN_NAME="${1:?Usage: qsub jobs/eval_class_subset_metrics.sh <run_name under outputs/cnn_vig_hybrid/> [classes] [val|test]}"
CLASSES="${2:-SCC,AK,NV}"
SPLIT="${3:-val}"
case "$SPLIT" in val|test) ;; *)
  echo "invalid split '$SPLIT'; expected 'val' or 'test'" >&2; exit 2 ;;
esac

trap 'rc=$?; [[ $rc -ne 0 ]] && echo "=== JOB FAILED (exit $rc) run=$RUN_NAME classes=$CLASSES split=$SPLIT job=${JOB_ID:-na} ===" >&2; exit $rc' EXIT

[[ -f scripts/eval_class_subset_metrics.py ]] || {
  echo "working directory is $(pwd), which does not contain the eval script." >&2
  echo "Fix the '#\$ -wd' directive at the top of this script." >&2; exit 3; }

CHECKPOINT="outputs/cnn_vig_hybrid/${RUN_NAME}/best.pt"
[[ -f "$CHECKPOINT" ]] || { echo "ERROR: $CHECKPOINT not found" >&2; exit 3; }

# SPLIT only picks WHICH file to point --val-csv at (the python script's own
# flag is deliberately always named --val-csv, val by default, so using
# 'test' here is always a conscious per-invocation choice, never a default --
# see its own docstring on this project's standing rule about the test split).
DATA_DIR="${DATA_DIR:-data/processed/isic2019/split_v6_fov}"
IMAGE_DIR="${IMAGE_DIR:-data/raw/isic2019/train_images/ISIC_2019_Training_Input}"
CSV="${DATA_DIR}/${SPLIT}.csv"
[[ -f "$CSV" ]] || { echo "missing split file: $CSV" >&2; exit 3; }
[[ -d "$IMAGE_DIR" ]] || { echo "missing image dir: $IMAGE_DIR" >&2; exit 3; }

CLASSES_SLUG="$(echo "$CLASSES" | tr ',' '_')"
OUT_TXT="outputs/cnn_vig_hybrid/${RUN_NAME}/class_subset_${CLASSES_SLUG}_${SPLIT}.txt"
[[ -f "$OUT_TXT" ]] && {
  echo "ERROR: $OUT_TXT already exists; move it aside to rerun" >&2; exit 6; }

module load python/miniconda3/24.3.0-0
set +u
source "${UCL_CONDA_PATH:-/shared/ucl/apps/miniconda/24.3.0-0}/etc/profile.d/conda.sh"
conda activate skinfair-gpu
set -u
[[ "${CONDA_DEFAULT_ENV:-}" == "skinfair-gpu" ]] || {
  echo "conda env is '${CONDA_DEFAULT_ENV:-<none>}', expected skinfair-gpu" >&2; exit 4; }

echo "=== run=$RUN_NAME classes=$CLASSES split=$SPLIT job=${JOB_ID:-na} host=$(hostname) ==="
echo "    checkpoint=$CHECKPOINT  csv=$CSV"
echo "    started $(date -Is)"
nvidia-smi

python3 scripts/eval_class_subset_metrics.py \
    --checkpoint "$CHECKPOINT" \
    --val-csv "$CSV" \
    --image-dir "$IMAGE_DIR" \
    --classes "$CLASSES" \
    --batch-size 32 --num-workers 3 \
    | tee "$OUT_TXT"

echo "=== finished $(date -Is): $OUT_TXT ==="
