#!/bin/bash -l
# ---------------------------------------------------------------------------
# Myriad (SGE) training job for the ResNet-50 + mask-aware ViG hybrid
# (models/cnn_vig_hybrid.py / train_cnn_vig_hybrid.py).
#
#   qsub -N cvig_none_s42 jobs/train_cnn_vig_hybrid.sh none 42
#   qsub -N cvig_raw_s42  jobs/train_cnn_vig_hybrid.sh raw  42
#
# Uses the SAME lesion-grouped split as the mask-research ViGNN line
# (tools/ablation.sh's "final" recipe), split_v6_fov -- not the FairPrune
# image-level split -- and initialises from the ResNet-50/320 checkpoint
# trained on that same split (tools/cnn_performance.sh), so the CNN branch
# and the ViG branch are trained/evaluated on identical data.
#
# NOT SUBMITTED BY THIS FILE. This script only exists so the exact command
# is ready; qsub is invoked separately, by hand, once the run is approved.
# ---------------------------------------------------------------------------

# -- Resources --------------------------------------------------------------
# mem is PER CORE on Myriad: 8G x 4 = 32G total. h_rt is a HARD limit; best.pt
# from the last improving epoch survives a kill, there is no resume. The
# none/seed42 run that established EARLY_STOP_FROM_EPOCH/EARLY_STOP_PATIENCE
# below averaged ~212s/epoch; up to EARLY_STOP_FROM_EPOCH+EARLY_STOP_PATIENCE
# (31) epochs is ~1h50m at that rate, so 4h leaves real margin for queue/setup
# overhead or a slower node -- if the first few epochs' own printed per-epoch
# time still project past this, qdel and resubmit with more time rather than
# letting it run into the wall (last.pt from every completed epoch survives
# the kill either way).
# Override without editing:  qsub -l h_rt=6:00:00 ...
#$ -l gpu=1
#$ -pe smp 4
#$ -l mem=8G
#$ -l tmpfs=10G
#$ -l h_rt=4:00:00
#$ -N cnn_vig_hybrid
# Restrict to a GPU family with -ac allow=L (A100 40G) or allow=EF (V100);
# left unset, any GPU node fits this at 320px/batch 16.
#
# -wd must be a LITERAL path -- SGE does not expand $USER/$VAR here.
#$ -cwd
# The -o/-e directory must exist before submission; SGE will not create it.
#   mkdir -p jobs/logs
#$ -o jobs/logs/
#$ -e jobs/logs/

set -euo pipefail

MASK_MODE="${1:?Usage: qsub jobs/train_cnn_vig_hybrid.sh <none|raw|hard_qc|soft> [seed]}"
SEED="${2:-42}"
case "$MASK_MODE" in
  none|raw|hard_qc|soft|raw_residual|soft_residual|prob_geom_residual|prob_geom_quality_residual| \
  prob_geom_quality_roi_dual) ;;
  *)
    echo "invalid mask_mode '$MASK_MODE'; expected one of: none raw hard_qc soft raw_residual " \
        "soft_residual prob_geom_residual prob_geom_quality_residual " \
        "prob_geom_quality_roi_dual" >&2
    exit 2 ;;
esac
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "seed must be an integer, got '$SEED'" >&2; exit 2; }

trap 'rc=$?; [[ $rc -ne 0 ]] && echo "=== JOB FAILED (exit $rc) mask_mode=$MASK_MODE seed=$SEED job=${JOB_ID:-na} ===" >&2; exit $rc' EXIT

# -- Everything cheap happens before the GPU is touched ----------------------
[[ -f train_cnn_vig_hybrid.py ]] || {
  echo "working directory is $(pwd), which does not contain train_cnn_vig_hybrid.py." >&2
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

# The ResNet-50/320 checkpoint trained on split_v6_fov by jobs/cnn_performance.sh.
# Confirmed by reading each checkpoint's OWN stored config (audit_split_v4_vs_v6.py,
# 2026-09-05): only this one resnet50_320_seed<N> family exists on the cluster, and
# all three seeds (42/123/2024) have config["args"]["metadata_csv"] pointing at
# split_v6_fov/train.csv -- there is no separate split_v4_full-trained family, so
# no ambiguity about which checkpoint to initialise from.
INIT="${INIT:-outputs/cnn_performance/resnet50_320_seed${SEED}/best.pt}"
[[ -f "$INIT" ]] || {
  echo "ERROR: $INIT not found. Train the matching CNN checkpoint first:" >&2
  echo "  qsub jobs/cnn_performance.sh ${SEED}" >&2; exit 5; }

# Override at submit time to avoid colliding with an earlier run at the
# default name, e.g. a prior attempt whose early-stopping cut the joint phase
# off too soon:  qsub -v RUN_NAME=cnn_vig_none_seed42_v2 ...
RUN_NAME="${RUN_NAME:-cnn_vig_${MASK_MODE}_seed${SEED}}"
OUT="outputs/cnn_vig_hybrid/${RUN_NAME}"
[[ -f "${OUT}/best.pt" ]] && {
  echo "ERROR: ${OUT}/best.pt already exists; set RUN_NAME=... to use a fresh directory" >&2
  exit 6; }

# Grace period after the vig_warmup->joint transition, and patience once that
# grace period ends, before early stopping gives up on the run. Defaults
# reflect what cnn_vig_none_seed42's first attempt (2026-09) actually needed:
# val_fused_macro_f1 dropped hard on the FIRST joint epoch (layer4 unfreezing
# into a fresh Adam optimizer with a large one-batch gradient norm, ~14-20
# pre-clip vs. the graph/ViG branch's ~1) and took until epoch 14 to climb
# back to roughly the pre-transition level -- the previous defaults
# (early-stop-from-epoch = vig_warmup_epochs+2 = 6, patience = 10) declared
# "no improvement" and stopped at epoch 15, before the recovery had a chance
# to either plateau or exceed the warmup-only checkpoint. This is a
# per-experiment tuning fix, not a claim that every mask_mode will need
# exactly this much runway.
EARLY_STOP_FROM_EPOCH="${EARLY_STOP_FROM_EPOCH:-16}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-15}"

# 'fused_plus_vig' (default) is the original recipe, unchanged. 'fused_only'
# is the v3 ablation: drop the auxiliary 0.2*L_vig term from the JOINT phase's
# loss (vig_warmup is unaffected either way -- see train_cnn_vig_hybrid.py's
# --joint-loss help text). Only submit fused_only once
# scripts/diagnose_layer4_gradient_conflict.py has actually shown
# grad_layer4(L_fused) and grad_layer4(L_vig) substantially conflicting on
# real batches -- this flag existing is not itself evidence that it should be
# used.  qsub -v JOINT_LOSS=fused_only,RUN_NAME=cnn_vig_none_seed42_v3 ...
JOINT_LOSS="${JOINT_LOSS:-fused_plus_vig}"
case "$JOINT_LOSS" in fused_plus_vig|fused_only) ;; *)
  echo "invalid JOINT_LOSS '$JOINT_LOSS'; expected fused_plus_vig or fused_only" >&2; exit 2 ;;
esac

# Control run: layer4 stays frozen for the ENTIRE run (Stage 2 trains only
# graph_builder+vig+fusion_logit, no layer4 optimizer group at all) -- isolates
# how much of the joint-phase gain is layer4 fine-tuning itself vs. the
# graph/ViG branch and fusion gate alone. Needs its own RUN_NAME: the default
# name collides with the existing (layer4-unfrozen) run at the same
# mask_mode/seed.
#   qsub -v FREEZE_LAYER4=1,RUN_NAME=cnn_vig_none_seed42_layer4frozen ...
FREEZE_LAYER4_FLAG=""
[[ "${FREEZE_LAYER4:-0}" == "1" ]] && FREEZE_LAYER4_FLAG="--freeze-layer4"

# Produce <out>/post_warmup.pt and exit before any joint-phase batch runs --
# for scripts/diagnose_stage_transition.py. A dedicated run with this set
# finishes in ~vig-warmup-epochs epochs, not the full run.
#   qsub -v STOP_AFTER_WARMUP=1,RUN_NAME=cnn_vig_none_seed42_capture ...
STOP_AFTER_WARMUP_FLAG=""
[[ "${STOP_AFTER_WARMUP:-0}" == "1" ]] && STOP_AFTER_WARMUP_FLAG="--stop-after-warmup"

# mask_mode in (prob_geom_residual, prob_geom_quality_residual) only: a real
# soft-segmentation probability map column, if one exists on this split. Left
# unset (the default), these two modes fall back to running the p/d/u
# geometry on the existing binary lesion mask instead -- printed as an
# explicit warning by graph_builder.py, never silently -- which still
# exercises the signed-distance/entropy plumbing without claiming
# probabilistic segmentation.
#   qsub -v MASK_PROB_COL=mask_prob_path,RUN_NAME=cnn_vig_probgeom_seed42 ...
MASK_PROB_COL_FLAG=""
[[ -n "${MASK_PROB_COL:-}" ]] && MASK_PROB_COL_FLAG="--mask-prob-col ${MASK_PROB_COL}"
MASK_PROB_DIR_FLAG=""
[[ -n "${MASK_PROB_DIR:-}" ]] && MASK_PROB_DIR_FLAG="--mask-prob-dir ${MASK_PROB_DIR}"
# p / pd / pdu ablation over which geometric factor(s) reach the residual
# encoder (see train_cnn_vig_hybrid.py's --mask-geometry-components help).
MASK_GEOMETRY_COMPONENTS="${MASK_GEOMETRY_COMPONENTS:-pdu}"

# mask_mode == prob_geom_quality_roi_dual only: square-crop scale factor for
# the mask-guided ROI (side = ROI_SCALE * max(bbox_w, bbox_h), cropped at the
# ORIGINAL image resolution before the global resize -- see
# data_loader.py::lesion_roi_box). Fixed at 1.25 for this first experiment
# and NOT intended to be swept for a validation-set F1 bump; overridable only
# for exact reproducibility if a rerun at a different value is later decided
# on for its own reasons.  qsub -v ROI_SCALE=1.25,RUN_NAME=... ...
ROI_SCALE="${ROI_SCALE:-1.25}"

# -- Environment -------------------------------------------------------------
module load python/miniconda3/24.3.0-0
set +u
source "${UCL_CONDA_PATH:-/shared/ucl/apps/miniconda/24.3.0-0}/etc/profile.d/conda.sh"
conda activate skinfair-gpu
set -u
[[ "${CONDA_DEFAULT_ENV:-}" == "skinfair-gpu" ]] || {
  echo "conda env is '${CONDA_DEFAULT_ENV:-<none>}', expected skinfair-gpu" >&2; exit 4; }
echo "python: $(which python3)"

# Pre-flight. Everything here fails in seconds rather than mid-epoch.
TRAIN_CSV="$TRAIN_CSV" IMAGE_DIR="$IMAGE_DIR" INIT="$INIT" SEED="$SEED" \
DATA_DIR="$DATA_DIR" MASK_MODE="$MASK_MODE" python3 - <<'PYCHECK' || exit 4
import os, sys

import torch
if not torch.cuda.is_available():
    sys.exit("no CUDA device visible: the job was scheduled without a usable GPU")
print(f"torch {torch.__version__}  device {torch.cuda.get_device_name(0)}", flush=True)

from models.cnn_vig_hybrid import CNNViGHybrid, CNNViGHybridConfig  # noqa: F401

import pandas as pd
csv_path, image_dir = os.environ["TRAIN_CSV"], os.environ["IMAGE_DIR"]
frame = pd.read_csv(csv_path)
missing = [c for c in ("image", "label", "sex", "mask_path") if c not in frame.columns]
if missing:
    sys.exit(f"{csv_path} lacks column(s) {missing}; present: {list(frame.columns)}")
if (os.environ["MASK_MODE"] in ("soft_residual", "prob_geom_quality_residual")
       and "mask_quality" not in frame.columns):
    sys.exit(f"--mask-mode {os.environ['MASK_MODE']} requires a 'mask_quality' column in "
             f"{csv_path}, but it is absent -- refusing to silently behave like its "
             f"unweighted sibling instead.")

# Checkpoint/split consistency dashboard -- printed unconditionally so a
# path or protocol mismatch is visible in the job's own log rather than only
# discoverable later by re-auditing outputs/. train_cnn_performance.py saves
# config["args"] = vars(args), which is where metadata_csv/val_csv/seed live
# (see scripts/audit_split_v4_vs_v6.py, used to confirm all three real
# resnet50_320 checkpoints on the cluster are seed{42,123,2024} trained on
# split_v6_fov, 2026-09-05).
requested_seed = int(os.environ["SEED"])
init = os.environ["INIT"]
ckpt = torch.load(init, map_location="cpu", weights_only=False)
args = (ckpt.get("config") or {}).get("args", {})
ckpt_seed = args.get("seed")
ckpt_metadata_csv = args.get("metadata_csv")
ckpt_val_csv = args.get("val_csv")
label_to_index = ckpt.get("label_to_index")

print("=== checkpoint/split consistency check ===", flush=True)
print(f"  requested seed:          {requested_seed}", flush=True)
print(f"  checkpoint path:         {init}", flush=True)
print(f"  checkpoint stored seed:  {ckpt_seed}", flush=True)
print(f"  checkpoint metadata_csv: {ckpt_metadata_csv}", flush=True)
print(f"  checkpoint val_csv:      {ckpt_val_csv}", flush=True)
print(f"  label_to_index:          {label_to_index}", flush=True)

expected_split = os.environ["DATA_DIR"]
split_tag = "split_v6_fov"
if not (ckpt_metadata_csv and split_tag in ckpt_metadata_csv
       and ckpt_val_csv and split_tag in ckpt_val_csv):
    sys.exit(f"ERROR: checkpoint {init} was not trained on {split_tag} "
             f"(metadata_csv={ckpt_metadata_csv!r}, val_csv={ckpt_val_csv!r}) -- "
             f"this run uses {expected_split}, refusing to mix protocols")
if ckpt_seed is not None and int(ckpt_seed) != requested_seed:
    print(f"  WARNING: checkpoint was trained with seed {ckpt_seed}, this run "
         f"requests seed {requested_seed} -- not seed-matched by construction "
         f"(see train_hybrid.py's docstring for why that usually matters)", flush=True)
print("=== end consistency check ===", flush=True)
PYCHECK

echo "=== mask_mode=$MASK_MODE seed=$SEED job=${JOB_ID:-na} host=$(hostname) ==="
echo "    out=$OUT  init=$INIT  run_name=$RUN_NAME"
echo "    early_stop_from_epoch=$EARLY_STOP_FROM_EPOCH  early_stop_patience=$EARLY_STOP_PATIENCE"
echo "    joint_loss=$JOINT_LOSS  freeze_layer4=${FREEZE_LAYER4:-0}  stop_after_warmup=${STOP_AFTER_WARMUP:-0}"
echo "    mask_prob_col=${MASK_PROB_COL:-<none, binary-geometry fallback>}  " \
     "mask_geometry_components=${MASK_GEOMETRY_COMPONENTS}"
[[ "$MASK_MODE" == "prob_geom_quality_roi_dual" ]] && echo "    roi_scale=${ROI_SCALE}"
echo "    started $(date -Is)"
nvidia-smi

python3 train_cnn_vig_hybrid.py \
    --metadata-csv "$TRAIN_CSV" \
    --val-csv "$VAL_CSV" \
    --image-dir "$IMAGE_DIR" \
    --image-id-col image --label-col label --age-col age_approx --sex-col sex \
    --mask-col mask_path --mask-mode "$MASK_MODE" \
    --mask-geometry-components "$MASK_GEOMETRY_COMPONENTS" \
    --roi-scale "$ROI_SCALE" \
    --init-from "$INIT" \
    --output-root outputs/cnn_vig_hybrid --run-name "$RUN_NAME" \
    --img-size 320 --batch-size 16 --num-workers 3 \
    --early-stop-from-epoch "$EARLY_STOP_FROM_EPOCH" \
    --early-stop-patience "$EARLY_STOP_PATIENCE" \
    --joint-loss "$JOINT_LOSS" \
    $FREEZE_LAYER4_FLAG $STOP_AFTER_WARMUP_FLAG $MASK_PROB_COL_FLAG $MASK_PROB_DIR_FLAG \
    --seed "$SEED"

echo "=== finished $(date -Is): ${OUT}/best.pt ==="
ls -la "$OUT"
