# Mask-Aware Graph Reasoning for Fair Skin Lesion Classification

Code accompanying an MSc thesis on **whether automatically generated lesion
masks are reliable across skin tones, and whether they help a classifier**.
The work is on ISIC 2019 (eight diagnostic classes, with a seven-class
reporting view).

The study has two parts:

1. **Mask reliability audit.** Each image gets a deterministic lesion mask
   (hair removal → highlight suppression → field-of-view correction → Otsu →
   Chan–Vese) plus geometric quality-control (QC) statistics. QC admission is
   then compared across photometrically inferred (ITA) skin-tone groups. No
   classifier is involved in this part.
2. **Mask utility in classification.** A ResNet-50 CNN anchor is compared with
   a *CNN-anchored residual graph* model. The graph branch (a Vision GNN over
   the 10×10 ResNet-50 feature map) adds a learned correction to the frozen CNN
   logits. Variants differ only in what mask information the graph nodes
   receive. Predictive performance and sex fairness (EOpp0, EOpp1, EOdd) are
   reported.

A preliminary *direct Mask-ViG* (ResNet-18, 7×7 grid, mask indicators
concatenated directly with node features) is kept as the Stage I baseline.

---

## Repository layout

```text
.
├── preprocess.py                  # Hair/highlight removal, FOV detection, Otsu + Chan–Vese masks, ITA skin tone
├── build_lesion_masks.py          # Batch mask generation + geometric QC manifest (CPU, multiprocess)
├── prepare_dataset.py             # Merge metadata/labels/masks, label skin tone, grouped stratified train/val/test split
├── data_loader.py                 # SkinLesionDataset, augmentation, fair sampling, mask ROI cropping
├── graph_builder.py               # Image/feature map → graph: node tokens, mask descriptors, spatial + KNN edges
├── models/
│   ├── vig_encoder.py             # ViG encoder (typed max-relative graph conv + FFN)
│   ├── cnn_vig_hybrid.py          # Final model: ResNet-50 anchor + residual ViG branch (z = z_cnn + α·z_vig)
│   └── patch_align.py             # Patch–text alignment module used by the Stage I model
│
├── train_prune.py                 # Stage I: direct Mask-ViG training (mask modes none/raw/hard_qc/soft)
├── evaluate_checkpoints.py        # Stage I: re-evaluate saved checkpoints (AUROC, per-group metrics)
├── diagnose_graph_topology_bias.py    # Stage I: graph topology statistics by group (appendix)
├── diagnose_mask_bias_propagation.py  # Stage I: SNNL-based check of group information in node representations
│
├── train_cnn_performance.py       # CNN anchor: ResNet-50 @ 320×320
├── evaluate_cnn_performance.py    # CNN anchor evaluation
├── train_cnn_vig_hybrid.py        # Stage II: two-phase residual hybrid training (ViG warm-up → joint)
├── evaluate_cnn_vig_hybrid_test.py    # Stage II: one-time locked test-set evaluation
├── evaluate_uq.py                 # Shared metrics: macro-F1/AUROC, 7-class merge, group fairness, split guards
│
├── scripts/
│   ├── eval_cnn_vig_hybrid_sex_fairness.py  # Sex EOpp0/EOpp1/EOdd for a hybrid checkpoint
│   ├── eval_class_subset_metrics.py         # Metrics restricted to a class subset
│   ├── eval_cnn_performance_7class.py       # Seven-class re-evaluation of CNN checkpoints
│   ├── roi_occupancy_report.py              # Lesion-ROI crop statistics
│   ├── roi_sanity_panel.py                  # Visual check of ROI crops
│   ├── fig_image_to_graph_final.py          # Thesis figure: final image-to-graph construction
│   ├── fig_mask_residual_channels.py        # Thesis figure: residual mask descriptor channels
│   └── test_*.py                            # Self-contained checks for the hybrid (see "Tests")
│
├── tools/
│   ├── rebuild_fov.sh             # Generates the cluster jobs that rebuild masks + split_v6_fov
│   ├── collect_fov.py             # Collect post-FOV-correction Stage I runs into tables
│   ├── check_fov_group_shift.py   # Separate mask-quality change from skin-tone relabelling after FOV correction
│   └── figs/                      # Remaining thesis figure scripts (QC by tone, mask pipeline, overview, ...)
│
└── jobs/                          # SGE (qsub) job scripts for a UCL-style GPU cluster
```

---

## Installation

Python ≥ 3.10 is recommended.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Install `torch` / `torch-geometric` builds that match your CUDA version (see
the PyTorch and PyG install pages). `openai` is optional. Only an unused helper
in `models/patch_align.py` needs it.

---

## Data

Download ISIC 2019 (training images, metadata and ground truth) and place it
as follows. These are the default paths used by the job scripts:

```text
data/raw/isic2019/
├── ISIC_2019_Training_Metadata.csv
├── ISIC_2019_Training_GroundTruth_labeled.csv
└── train_images/ISIC_2019_Training_Input/*.jpg
```

`data/`, `outputs/` and checkpoints are git-ignored. No data or trained
weights are distributed with this repository.

---

## Pipeline

### 1. Masks, QC and the split

```bash
# Generate masks + QC manifest (CPU only; safe to resume)
python build_lesion_masks.py \
  --metadata-csv data/raw/isic2019/ISIC_2019_Training_Metadata.csv \
  --image-dir data/raw/isic2019/train_images/ISIC_2019_Training_Input \
  --image-id-col image \
  --output-mask-dir data/processed/isic2019/fov_run/masks \
  --output-manifest-csv data/processed/isic2019/fov_run/mask_manifest_fov.csv \
  --num-workers 12

# Merge labels + masks, infer skin tone, build the grouped train/val/test split
python prepare_dataset.py --help
```

`tools/rebuild_fov.sh` contains the exact settings used to produce
`data/processed/isic2019/split_v6_fov/{train,val,test}.csv`, the split used by
every reported Stage II experiment. Running it writes `jobs/rebuild_fov.sh`
and `jobs/train_fov.sh`.

### 2. CNN anchor

```bash
python train_cnn_performance.py \
  --metadata-csv data/processed/isic2019/split_v6_fov/train.csv \
  --val-csv      data/processed/isic2019/split_v6_fov/val.csv \
  --image-dir    data/raw/isic2019/train_images/ISIC_2019_Training_Input \
  --run-name resnet50_320_seed42 --seed 42
# cluster: qsub -N cnn_perf_s42 jobs/cnn_performance.sh 42
```

### 3. CNN-anchored residual graph (final model)

The CNN checkpoint from step 2 initialises the shared backbone and CNN head,
which stay frozen in the primary ablation. Training has two phases: a ViG
warm-up with α fixed at 0.05, then joint training of the graph branch and the
fusion gate.

```bash
python train_cnn_vig_hybrid.py \
  --metadata-csv data/processed/isic2019/split_v6_fov/train.csv \
  --val-csv      data/processed/isic2019/split_v6_fov/val.csv \
  --image-dir    data/raw/isic2019/train_images/ISIC_2019_Training_Input \
  --image-id-col image --label-col label --age-col age_approx --sex-col sex \
  --mask-col mask_path --mask-mode raw_residual \
  --init-from outputs/cnn_performance/resnet50_320_seed42/best.pt \
  --img-size 320 --seed 42
# cluster: qsub -N cvig_raw_s42 jobs/train_cnn_vig_hybrid.sh raw_residual 42
```

`--mask-mode` selects the ablation condition:

| Mode | Information given to the graph nodes |
|---|---|
| `none` | No mask (graph branch vs. CNN alone) |
| `raw_residual` | Mask coverage descriptor (lesion / boundary / surround) |
| `soft_residual` | Coverage weighted by continuous mask quality |
| `prob_geom_residual` | Coverage + distance-based geometry |
| `prob_geom_quality_residual` | Geometry weighted by mask quality |
| `prob_geom_quality_roi_dual` | Adds a gated, mask-guided lesion-crop view |
| `raw`, `hard_qc`, `soft` | Stage I-style direct mask concatenation (kept for comparison) |

Graph edges (8-neighbour spatial + cosine-KNN, k = 4) are always built from
visual tokens. Changing the mask mode therefore never changes the topology.

### 4. Evaluation

```bash
# One-time locked test evaluation (refuses to overwrite, refuses train/val CSVs)
qsub jobs/evaluate_cnn_vig_hybrid_test.sh <run_name>
bash jobs/submit_raw_residual_3seed_test.sh      # all three seeds of one condition

# Sex fairness (EOpp0 / EOpp1 / EOdd, mean over classes)
qsub jobs/eval_cnn_vig_hybrid_sex_fairness.sh <run_name> [val|test]

# Seven-class view of the CNN anchor
qsub jobs/eval_cnn_performance_7class.sh resnet50_320_seed42
```

Model selection uses validation data only. `best.pt` is selected on 8-class
validation fused macro-F1, and newer runs also save `best_7class.pt`. The test
split is evaluated once per run.

### Stage I (preliminary direct Mask-ViG)

```bash
python train_prune.py --help              # cluster: qsub jobs/train_mask_mode.sh <none|raw|hard_qc|soft>
python evaluate_checkpoints.py --help
```

---

## Tests

The `scripts/test_*.py` files are standalone checks. They build small CPU
models with `pretrained=False` and synthetic data, and need no dataset.
They cover phase-wise freezing and the optimiser groups, every residual mask
mode, the raw-residual pipeline, the ROI dual view and the seven-class merge.

```bash
python scripts/test_freeze_layer4_phases.py
python scripts/test_prob_geom_mask_mode.py
python scripts/test_raw_residual_mask_mode.py
python scripts/test_raw_residual_pipeline.py
python scripts/test_roi_dual_view.py
python scripts/test_seven_class_eval.py
```

Each prints `[PASS]` / `[FAIL]` lines.

---

## Cluster job scripts

The scripts in `jobs/` target an SGE scheduler (`qsub`) with a conda
environment named `skinfair-gpu` (`tools/rebuild_fov.sh` uses the CPU environment `skinfair`). They use `#$ -cwd`, so **submit them from the
repository root**. Data locations can be overridden with `qsub -v`, e.g.
`qsub -v DATA_DIR=...,IMAGE_DIR=... jobs/train_cnn_vig_hybrid.sh none 42`.
Adjust the `module load` / `conda activate` lines for your own cluster.

---

## Notes and limitations

- "Mask reliability" means heuristic geometric plausibility, measured against
  automated QC rules. It is not segmentation accuracy against expert masks.
- Skin tone is inferred photometrically (ITA over a peri-lesional ring inside
  the field of view). It is a proxy, not a self-reported attribute.
- Some code comments refer to an earlier GATv2-based hybrid
  (`train_hybrid.py`, `models/cnn_gnn_hybrid.py`). That line was superseded by
  the CNN+ViG residual model and has been removed from this repository.
