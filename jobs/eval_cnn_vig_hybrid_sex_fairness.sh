#!/bin/bash -l
# ---------------------------------------------------------------------------
# Sex EOpp1/EOpp0/EOdd for a models/cnn_vig_hybrid.py checkpoint
# (scripts/eval_cnn_vig_hybrid_sex_fairness.py). Inference-only over a full
# val/test split (thousands of images at 320px) -- too much for the login
# node, needs a real GPU job even though there is no training here.
#
#   qsub jobs/eval_cnn_vig_hybrid_sex_fairness.sh cnn_vig_none_seed42_v2
#   qsub jobs/eval_cnn_vig_hybrid_sex_fairness.sh cnn_vig_raw_residual_seed42 test
# ---------------------------------------------------------------------------
#$ -l gpu=1
#$ -pe smp 2
#$ -l mem=8G
#$ -l tmpfs=5G
#$ -l h_rt=0:30:00
#$ -N eval_sex_fair
#$ -cwd
#$ -o jobs/logs/
#$ -e jobs/logs/

set -euo pipefail

RUN_NAME="${1:?Usage: qsub jobs/eval_cnn_vig_hybrid_sex_fairness.sh <run_name under outputs/cnn_vig_hybrid/> [val|test]}"
SPLIT="${2:-val}"
case "$SPLIT" in val|test) ;; *)
  echo "invalid split '$SPLIT'; expected 'val' or 'test'" >&2; exit 2 ;;
esac

trap 'rc=$?; [[ $rc -ne 0 ]] && echo "=== JOB FAILED (exit $rc) run=$RUN_NAME split=$SPLIT job=${JOB_ID:-na} ===" >&2; exit $rc' EXIT

[[ -f scripts/eval_cnn_vig_hybrid_sex_fairness.py ]] || {
  echo "working directory is $(pwd), which does not contain the eval script." >&2
  echo "Fix the '#\$ -wd' directive at the top of this script." >&2; exit 3; }

CHECKPOINT="outputs/cnn_vig_hybrid/${RUN_NAME}/best.pt"
[[ -f "$CHECKPOINT" ]] || { echo "ERROR: $CHECKPOINT not found" >&2; exit 3; }

DATA_DIR="${DATA_DIR:-data/processed/isic2019/split_v6_fov}"
IMAGE_DIR="${IMAGE_DIR:-data/raw/isic2019/train_images/ISIC_2019_Training_Input}"
CSV="${DATA_DIR}/${SPLIT}.csv"
[[ -f "$CSV" ]] || { echo "missing split file: $CSV" >&2; exit 3; }
[[ -d "$IMAGE_DIR" ]] || { echo "missing image dir: $IMAGE_DIR" >&2; exit 3; }

OUT_JSON="outputs/cnn_vig_hybrid/${RUN_NAME}/sex_fairness_${SPLIT}.json"
[[ -f "$OUT_JSON" ]] && {
  echo "ERROR: $OUT_JSON already exists; move it aside to rerun" >&2; exit 6; }

module load python/miniconda3/24.3.0-0
set +u
source "${UCL_CONDA_PATH:-/shared/ucl/apps/miniconda/24.3.0-0}/etc/profile.d/conda.sh"
conda activate skinfair-gpu
set -u
[[ "${CONDA_DEFAULT_ENV:-}" == "skinfair-gpu" ]] || {
  echo "conda env is '${CONDA_DEFAULT_ENV:-<none>}', expected skinfair-gpu" >&2; exit 4; }

echo "=== run=$RUN_NAME split=$SPLIT job=${JOB_ID:-na} host=$(hostname) ==="
echo "    checkpoint=$CHECKPOINT  csv=$CSV"
echo "    started $(date -Is)"
nvidia-smi

python3 scripts/eval_cnn_vig_hybrid_sex_fairness.py \
    --checkpoint "$CHECKPOINT" \
    --csv "$CSV" \
    --image-dir "$IMAGE_DIR" \
    --batch-size 32 --num-workers 3 \
    --output-json "$OUT_JSON"

echo "=== finished $(date -Is): $OUT_JSON ==="
