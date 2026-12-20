#!/bin/bash -l
# Myriad (SGE) job: train_prune.py under one --mask-mode variant.
# Submit with:  qsub jobs/train_mask_mode.sh <none|hard_qc|raw|soft>
# For the mask_gate response curve (thesis Fig. 3.3) you specifically need:
#   qsub jobs/train_mask_mode.sh soft

#$ -l gpu=1
#$ -pe smp 4
#$ -l mem=16G
#$ -l tmpfs=15G
#$ -l h_rt=8:00:00
#$ -N train_mask_mode
#$ -cwd
#$ -o jobs/logs/
#$ -e jobs/logs/

set -euo pipefail

MODE="${1:?Usage: qsub jobs/train_mask_mode.sh <none|hard_qc|raw|soft>}"
case "$MODE" in
  none|hard_qc|raw|soft) ;;
  *) echo "invalid mask_mode '$MODE', must be one of: none hard_qc raw soft" >&2; exit 1 ;;
esac

mkdir -p jobs/logs

module load miniconda3
# Adjust the env name below if it doesn't match your actual Myriad setup --
# this is carried over from prior notes, not re-verified this session.
source activate skinfair-gpu

# Pretrained resnet18 weights are downloaded via torchvision on first use
# (graph_builder.py's CNNFeatureExtractor, weights="DEFAULT"); GPU compute
# nodes on Myriad have no outbound internet. Warm the cache on the login
# node BEFORE submitting this job:
#   python3 -c "from torchvision import models; models.resnet18(weights='DEFAULT')"
# so ~/.cache/torch/hub/checkpoints/ is already populated when this runs.

DATA_DIR="data/processed/isic2019/split_v4_full"
IMAGE_DIR="data/raw/isic2019/train_images/ISIC_2019_Training_Input"
CHECKPOINT_DIR="outputs/checkpoints/mask_mode_${MODE}"

echo "mask_mode=${MODE} checkpoint_dir=${CHECKPOINT_DIR}"

python3 train_prune.py \
  --metadata-csv "${DATA_DIR}/train.csv" \
  --val-csv "${DATA_DIR}/val.csv" \
  --test-csv "${DATA_DIR}/test.csv" \
  --image-dir "${IMAGE_DIR}" \
  --image-id-col image \
  --clinical-cols age_approx sex anatom_site_general \
  --age-col age_approx \
  --sex-col sex \
  --mask-mode "${MODE}" \
  --align-weight 0 \
  --prune-rate 0 \
  --early-stop-patience 5 \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --epochs 20 \
  --batch-size 16 \
  --seed 42

echo "done: ${CHECKPOINT_DIR}/best.pt"
