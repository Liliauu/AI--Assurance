#!/bin/bash -l
# ---------------------------------------------------------------------------
# ONE-TIME, LOCKED test-set evaluation (evaluate_cnn_vig_hybrid_test.py) for
# a models/cnn_vig_hybrid.py checkpoint. Inference-only, but over the full
# test split at 320px -- needs a real GPU job, not the login node.
#
#   qsub jobs/evaluate_cnn_vig_hybrid_test.sh cnn_vig_raw_residual_seed42
#
# This script does NOT pass --allow-rerun. If the output already exists the
# job fails on purpose -- move the old file aside (or edit this script for a
# deliberate, documented exception) rather than making silent reruns easy
# from a job script.
# ---------------------------------------------------------------------------
#$ -l gpu=1
#$ -pe smp 2
#$ -l mem=8G
#$ -l tmpfs=5G
#$ -l h_rt=0:45:00
#$ -N eval_cvig_test
#$ -cwd
#$ -o jobs/logs/
#$ -e jobs/logs/

set -euo pipefail

RUN_NAME="${1:?Usage: qsub jobs/evaluate_cnn_vig_hybrid_test.sh <run_name under outputs/cnn_vig_hybrid/>}"

trap 'rc=$?; [[ $rc -ne 0 ]] && echo "=== JOB FAILED (exit $rc) run=$RUN_NAME job=${JOB_ID:-na} ===" >&2; exit $rc' EXIT

[[ -f evaluate_cnn_vig_hybrid_test.py ]] || {
  echo "working directory is $(pwd), which does not contain evaluate_cnn_vig_hybrid_test.py." >&2
  echo "Fix the '#\$ -wd' directive at the top of this script." >&2; exit 3; }

CHECKPOINT="outputs/cnn_vig_hybrid/${RUN_NAME}/best.pt"
[[ -f "$CHECKPOINT" ]] || { echo "ERROR: $CHECKPOINT not found" >&2; exit 3; }

DATA_DIR="${DATA_DIR:-data/processed/isic2019/split_v6_fov}"
IMAGE_DIR="${IMAGE_DIR:-data/raw/isic2019/train_images/ISIC_2019_Training_Input}"
TEST_CSV="${DATA_DIR}/test.csv"
[[ -f "$TEST_CSV" ]] || { echo "missing split file: $TEST_CSV" >&2; exit 3; }
[[ -d "$IMAGE_DIR" ]] || { echo "missing image dir: $IMAGE_DIR" >&2; exit 3; }

OUT_JSON="outputs/cnn_vig_hybrid/${RUN_NAME}/test_results.json"

module load python/miniconda3/24.3.0-0
set +u
source "${UCL_CONDA_PATH:-/shared/ucl/apps/miniconda/24.3.0-0}/etc/profile.d/conda.sh"
conda activate skinfair-gpu
set -u
[[ "${CONDA_DEFAULT_ENV:-}" == "skinfair-gpu" ]] || {
  echo "conda env is '${CONDA_DEFAULT_ENV:-<none>}', expected skinfair-gpu" >&2; exit 4; }

echo "=== LOCKED TEST EVALUATION: run=$RUN_NAME job=${JOB_ID:-na} host=$(hostname) ==="
echo "    checkpoint=$CHECKPOINT  test_csv=$TEST_CSV"
echo "    started $(date -Is)"
nvidia-smi

python3 evaluate_cnn_vig_hybrid_test.py \
    --checkpoint "$CHECKPOINT" \
    --test-csv "$TEST_CSV" \
    --image-dir "$IMAGE_DIR" \
    --output-json "$OUT_JSON" \
    --batch-size 32 --num-workers 3

echo "=== finished $(date -Is): $OUT_JSON ==="
