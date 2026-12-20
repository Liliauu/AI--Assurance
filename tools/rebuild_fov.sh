cd ~/projects/ai_assurance
mkdir -p jobs outputs/logs

# ============================================================================
#  Stage 1 of 2: regenerate every mask with vignette exclusion, then relabel
#  skin tone and rebuild the split from the corrected manifest.
#  CPU only. Submit this first; jobs/train_fov.sh depends on its output.
# ============================================================================
cat > jobs/rebuild_fov.sh <<'EOF'
#!/bin/bash -l
#$ -S /bin/bash
#$ -cwd
#$ -N rebuild_fov
#$ -l h_rt=12:00:00
#$ -pe smp 12
#$ -l mem=4G
#$ -o outputs/logs/rebuild_fov.$JOB_ID.out
#$ -e outputs/logs/rebuild_fov.$JOB_ID.err

set -eo pipefail
module purge
module load python/miniconda3/24.3.0-0
source "$UCL_CONDA_PATH/etc/profile.d/conda.sh"
conda activate skinfair
hash -r
PYTHON="$CONDA_PREFIX/bin/python"

RAW_META="data/raw/isic2019/ISIC_2019_Training_Metadata.csv"
GT_CSV="data/raw/isic2019/ISIC_2019_Training_GroundTruth_labeled.csv"
IMAGE_DIR="data/raw/isic2019/train_images/ISIC_2019_Training_Input"
OUT_DIR="data/processed/isic2019/fov_run"
MASK_DIR="$OUT_DIR/masks"
MANIFEST="$OUT_DIR/mask_manifest_fov.csv"
SPLIT_OUT="data/processed/isic2019/split_v6_fov"

for f in "$RAW_META" "$GT_CSV" build_lesion_masks.py prepare_dataset.py preprocess.py; do
    [ -f "$f" ] || { echo "ERROR: missing $f"; exit 1; }
done
[ -d "$IMAGE_DIR" ] || { echo "ERROR: missing $IMAGE_DIR"; exit 1; }

# Refuse to run against a preprocess.py that predates either correction: the
# whole point of this rebuild is the vignette field, and relabelling without the
# b* guard would reproduce the sign-flip that made a fifth of the dataset read
# as the darkest tone.
for token in detect_field_of_view MIN_VALID_B_STAR VIGNETTE_MIN_FIELD_FRAC; do
    grep -q "$token" preprocess.py || { echo "ERROR: preprocess.py has no $token -- re-upload it."; exit 1; }
done
grep -q "preprocess_image_with_field" build_lesion_masks.py || {
    echo "ERROR: build_lesion_masks.py does not use preprocess_image_with_field -- re-upload it."; exit 1; }

mkdir -p "$MASK_DIR"

echo "========================================"
echo "Rebuild masks with vignette exclusion, then relabel and re-split"
echo "Date:      $(date)"
echo "Host:      $(hostname)"
echo "NSLOTS:    ${NSLOTS:-not_set}"
echo "Masks   -> $MASK_DIR"
echo "Manifest-> $MANIFEST"
echo "Split   -> $SPLIT_OUT"
echo "Settings:  $("$PYTHON" -c "from preprocess import PreprocessConfig as C; c=C(); print(f'dark_threshold={c.vignette_dark_threshold} erode_frac={c.vignette_erode_frac} min_field_frac={c.vignette_min_field_frac}')")"
echo "========================================"

# ---- 1. regenerate masks. build_lesion_masks.py resumes from the manifest, so
#         a walltime kill can be recovered by resubmitting this same job.
"$PYTHON" build_lesion_masks.py \
    --metadata-csv "$RAW_META" \
    --image-dir "$IMAGE_DIR" \
    --image-id-col image \
    --output-mask-dir "$MASK_DIR" \
    --output-manifest-csv "$MANIFEST" \
    --num-workers "${NSLOTS:-12}" \
    --log-every 1000

echo
echo "========================================"
echo "Masks rebuilt. Building split."
echo "========================================"

# ---- 2. split. Skin tone already comes from the manifest, computed on the
#         vignette-excluded ring, so no separate relabel pass is needed.
"$PYTHON" prepare_dataset.py \
    --metadata-csv "$RAW_META" \
    --ground-truth-csv "$GT_CSV" \
    --image-dir "$IMAGE_DIR" \
    --image-id-col image \
    --group-col lesion_id \
    --clinical-cols age_approx sex anatom_site_general \
    --mask-manifest-csv "$MANIFEST" \
    --output-dir "$SPLIT_OUT"

echo
echo "========================================"
echo "Comparison against the pre-correction manifest"
echo "========================================"
"$PYTHON" - <<'PYEOF'
import pandas as pd
old_path = "data/processed/isic2019/full_mask_run_fixed/mask_manifest_ita_fixed.csv"
new = pd.read_csv("data/processed/isic2019/fov_run/mask_manifest_fov.csv")
print(f"admission rate : {new.mask_available.mean():.3f}   (before correction: see old)")
print(f"mean quality   : {new.mask_quality.mean():.3f}")
print("\nborder_touch_ratio quantiles (the bimodality should have collapsed):")
print(new.border_touch_ratio.describe(percentiles=[.1,.25,.5,.75,.9]).round(3).to_string())
print("\npass rate and n by inferred tone:")
t = new.groupby("qc_skin_tone")["mask_available"].agg(["mean","count"]).rename(columns={"mean":"pass_rate","count":"n"})
print(t.round(3).to_string())
print(f"\nunknown share: {(new.qc_skin_tone=='unknown').mean()*100:.1f}%")
try:
    old = pd.read_csv(old_path)
    print(f"\n{'':<14}{'old':>18}{'new':>18}")
    print(f"{'admission':<14}{old.mask_available.mean():>18.3f}{new.mask_available.mean():>18.3f}")
    print(f"{'median border':<14}{old.border_touch_ratio.median():>18.3f}{new.border_touch_ratio.median():>18.3f}")
    print(f"{'unknown share':<14}{(old.qc_skin_tone=='unknown').mean():>18.3f}{(new.qc_skin_tone=='unknown').mean():>18.3f}")
    print(f"\n{'tone':<14}{'old n':>10}{'new n':>10}{'old pass':>11}{'new pass':>11}")
    for g in ["very_light","light","intermediate","tan","brown","dark","unknown"]:
        o = old[old.qc_skin_tone==g]; n = new[new.qc_skin_tone==g]
        if len(o) or len(n):
            print(f"{g:<14}{len(o):>10}{len(n):>10}"
                  f"{(o.mask_available.mean() if len(o) else float('nan')):>11.3f}"
                  f"{(n.mask_available.mean() if len(n) else float('nan')):>11.3f}")
except FileNotFoundError:
    print(f"\n(no pre-correction manifest at {old_path} to compare against)")
PYEOF

echo
echo "Split composition:"
"$PYTHON" - <<'PYEOF'
import pandas as pd
for name in ("train","val","test"):
    f = pd.read_csv(f"data/processed/isic2019/split_v6_fov/{name}.csv")
    avail = f.mask_available.mean() if "mask_available" in f else float("nan")
    print(f"  {name:<6} n={len(f):>6}  mask_available={avail:.3f}  "
          f"unknown_tone={(f.skin_tone=='unknown').mean()*100:.1f}%")
PYEOF

echo
echo "Run finished: $(date)"
EOF

# ============================================================================
#  Stage 2 of 2: retrain on the rebuilt split. Submit only once rebuild_fov
#  has finished and its numbers look right.
# ============================================================================
cat > jobs/train_fov.sh <<'EOF'
#!/bin/bash -l
#$ -S /bin/bash
#$ -cwd
#$ -N train_fov
#$ -l h_rt=12:00:00
#$ -l gpu=1
#$ -pe smp 4
#$ -l mem=24G
#$ -l tmpfs=20G
#$ -o outputs/logs/train_fov.$JOB_ID.out
#$ -e outputs/logs/train_fov.$JOB_ID.err

set -eo pipefail
module purge
module load python/miniconda3/24.3.0-0
source "$UCL_CONDA_PATH/etc/profile.d/conda.sh"
conda activate skinfair-gpu
hash -r
PYTHON="$CONDA_PREFIX/bin/python"

# Usage: qsub jobs/train_fov.sh <mask_mode> [seed] [recipe]
MASK_MODE="${1:?Usage: qsub jobs/train_fov.sh <none|hard_qc|raw|soft> [seed] [grid7|grid7_ng|base|ft|cosine|all]}"
SEED="${2:-42}"
RECIPE="${3:-grid7}"
case "$MASK_MODE" in none|hard_qc|raw|soft) ;; *) echo "ERROR: bad mask_mode"; exit 1;; esac
case "$SEED" in ''|*[!0-9]*) echo "ERROR: bad seed"; exit 1;; esac

# grid7 is the default: a 7x7 node grid matches ResNet-18's spatial output
# exactly, so no feature-map position is discarded before the mask is consulted.
# At the 4x4 default only 16 of 49 positions survive, and with a 0.67 core
# threshold the median lesion yields 2.6 core nodes while small lesions yield
# under one -- too coarse for the region semantics the study is about. Node and
# edge counts rise but parameter count and forward time do not.
GRID=7; BLOCKS=0; SCHED=constant; EPOCHS=20; PATIENCE=10; NOGRAPH=""
SAMPLING=class_balanced; BACKBONE_LR=1e-5
case "$RECIPE" in
    # v2 is the main recipe from here on. Two changes against grid7, both of
    # which address the same finding -- macro-F1 sat near 0.41 for every mask
    # mode, which is what you get when the visual features cannot adapt and the
    # sampler is spending its capacity on 40-image cells.
    #   layer4 unfrozen at a 20x lower LR, so dermoscopy can reshape the last
    #   convolutional stage without the ImageNet features collapsing;
    #   class_balanced sampling, which equalises the diagnosis marginal without
    #   forcing every diagnosis x tone cell to equal mass.
    v2)        BLOCKS=1; EPOCHS=30; PATIENCE=12 ;;
    v2_ng)     BLOCKS=1; EPOCHS=30; PATIENCE=12; NOGRAPH="--no-graph-conv" ;;
    # Sampler ablation: v2 but with the old joint-cell sampler, so the cost of
    # that fairness intervention is measured rather than assumed.
    v2_tone)   BLOCKS=1; EPOCHS=30; PATIENCE=12; SAMPLING=diagnosis_tone_balanced ;;
    # Backbone ablation: v2's sampler but the frozen backbone, isolating what
    # unfreezing layer4 alone buys.
    v2_frozen) BLOCKS=0; EPOCHS=30; PATIENCE=12 ;;
    grid7)     SAMPLING=diagnosis_tone_balanced ;;
    grid7_ng)  SAMPLING=diagnosis_tone_balanced; NOGRAPH="--no-graph-conv" ;;
    base)      GRID=4; SAMPLING=diagnosis_tone_balanced ;;
    ft)        BLOCKS=1; EPOCHS=30; PATIENCE=12; SAMPLING=diagnosis_tone_balanced ;;
    cosine)    SCHED=cosine; SAMPLING=diagnosis_tone_balanced ;;
    all)       BLOCKS=1; SCHED=cosine; EPOCHS=30; PATIENCE=12; SAMPLING=diagnosis_tone_balanced ;;
    *) echo "ERROR: unknown recipe '$RECIPE'"; exit 1;;
esac

SPLIT_DIR="data/processed/isic2019/split_v6_fov"
IMAGE_DIR="data/raw/isic2019/train_images/ISIC_2019_Training_Input"
# "fov_" prefix keeps these separate from the pre-correction runs, which stay on
# disk as the fallback result set.
CHECKPOINT_DIR="outputs/checkpoints/fov_${RECIPE}_${MASK_MODE}_seed${SEED}"

for csv in "$SPLIT_DIR/train.csv" "$SPLIT_DIR/val.csv" "$SPLIT_DIR/test.csv"; do
    [ -f "$csv" ] || { echo "ERROR: missing $csv -- has jobs/rebuild_fov.sh finished?"; exit 1; }
done
for flag in --backbone-trainable-blocks --backbone-lr --sampling-mode; do
    "$PYTHON" train_prune.py --help 2>&1 | grep -q -- "$flag" || {
        echo "ERROR: train_prune.py is out of date (no $flag) -- re-upload it."; exit 1; }
done

mkdir -p "$CHECKPOINT_DIR"
echo "========================================"
echo "FOV-corrected run: mask_mode=$MASK_MODE seed=$SEED recipe=$RECIPE"
echo "  grid=$GRID blocks=$BLOCKS sched=$SCHED epochs=$EPOCHS patience=$PATIENCE ${NOGRAPH:+no-graph-conv}"
echo "  sampling=$SAMPLING backbone_lr=$BACKBONE_LR"
echo "  split=$SPLIT_DIR  ckpt=$CHECKPOINT_DIR"
echo "  date=$(date)  host=$(hostname)"
echo "========================================"
nvidia-smi
echo "========================================"

"$PYTHON" train_prune.py \
    --metadata-csv "$SPLIT_DIR/train.csv" \
    --val-csv "$SPLIT_DIR/val.csv" \
    --test-csv "$SPLIT_DIR/test.csv" \
    --image-dir "$IMAGE_DIR" \
    --image-id-col image \
    --mask-col mask_path \
    --age-col age_approx \
    --label-col label \
    --mask-mode "$MASK_MODE" \
    --grid-size "$GRID" \
    --backbone-trainable-blocks "$BLOCKS" \
    --backbone-lr "$BACKBONE_LR" \
    --sampling-mode "$SAMPLING" \
    --lr-schedule "$SCHED" \
    $NOGRAPH \
    --align-weight 0 \
    --prune-rate 0.0 \
    --epochs "$EPOCHS" \
    --early-stop-patience "$PATIENCE" \
    --batch-size 16 \
    --num-workers 4 \
    --seed "$SEED" \
    --checkpoint-dir "$CHECKPOINT_DIR"

echo
echo "Run finished: $(date)"
ls -la "$CHECKPOINT_DIR"
EOF

echo "Wrote jobs/rebuild_fov.sh and jobs/train_fov.sh"
echo
echo "STEP 1 (CPU, several hours; resumable -- resubmit the same job if it hits walltime):"
echo "  qsub jobs/rebuild_fov.sh"
echo
echo "STEP 2 (only after step 1 finishes and its numbers look right):"
echo "  # main ablation, 12 jobs, 7x7 node grid"
echo "  for m in none raw hard_qc soft; do for s in 42 123 2024; do"
echo "      qsub jobs/train_fov.sh \$m \$s v2"
echo "  done; done"
echo
echo "  # non-relational control for the ablation table's CNN row, 3 jobs"
echo "  for s in 42 123 2024; do qsub jobs/train_fov.sh none \$s v2_ng; done"
