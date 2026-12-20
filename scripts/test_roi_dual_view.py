"""Invariant tests for mask_mode="prob_geom_quality_roi_dual" (the mask-guided
lesion ROI dual-view second forward pass, models/cnn_vig_hybrid.py +
data_loader.py). Pure-tensor / synthetic-file tests, no cluster GPU needed --
run locally:

    python scripts/test_roi_dual_view.py

Covers, in order:
  A. Gate-zero exactness at init: roi_gamma == 0 exactly at construction, so
     final logits == existing (no-ROI) logits exactly, regardless of
     roi_available/mask_quality.
  B. Missing-mask exactness: once roi_gamma has been perturbed away from
     zero, roi_available=0 must still force final logits == existing logits
     exactly (the availability gate, not the value of gamma, is what must
     hold this row's contribution at zero).
  C. Full-image RGB tensor identity: enabling include_roi must not change
     the `image` tensor a sample produces, versus include_roi=False.
  D. No second ResNet50: the roi_dual model has exactly num_classes more
     parameters than the plain prob_geom_quality_residual model (the ROI
     gate only) -- not ~23M more (a second backbone).
  E. ROI never reaches the graph/ViG branch: cnn_logits, existing_logits,
     vig_logits and node_embeddings are identical regardless of which
     roi_image is supplied (two different random ROI crops), and the graph
     built by graph_builder (edge_index included) is bit-identical to the
     plain prob_geom_quality_residual model's, given identical weights.
  F. ROI is cropped at ORIGINAL resolution before the img_size resize: the
     dataset's roi_image matches a manual crop-then-resize-once computation
     on the un-resized on-disk image/mask, and differs from the forbidden
     resize-then-crop-then-resize-again order.
  G. Missing/degenerate mask does not crash: absent mask file and an
     all-zero (no positive pixels) mask both fall back to
     roi_available=False with a placeholder tensor, not an exception.
  H. roi_fusion_logit actually has an optimizer group, in BOTH the
     vig_warmup and joint phases -- a real regression caught while building
     this feature: the parameter had requires_grad=True and received
     gradients, but was never added to any optimizer's param_groups, so it
     silently never moved off exactly 0 for the whole run.
  I. mask_quality=NaN (an existing, independent data_loader.py quirk: a
     missing value on a numeric-dtype mask_quality column can surface as a
     literal NaN rather than the intended 1.0/0.0 default) must not poison
     the ROI delta via `avail * q` when avail=0 for that row (0 * nan = nan,
     not 0) -- a real bug caught by the end-to-end smoke test that the pure-
     tensor tests above did not exercise, since they never used mask_quality
     containing an actual NaN.
  J. roi_bbox_area_ratio (raw lesion bbox/image area), roi_crop_area_ratio
     (the FINAL square+roi_scale-expanded+boundary-clamped crop/image area --
     the actual box passed to image.crop()) and roi_magnification
     (1/sqrt(roi_crop_area_ratio)) are all NaN exactly when roi_available is
     False, match a manual computation from the on-disk mask when True, and
     a dedicated case proves the two ratios are NOT interchangeable: a bbox
     that looks modest (roi_bbox_area_ratio < 0.8) can still expand into a
     near-full-image crop (roi_crop_area_ratio >= 0.8) once square
     conversion and the roi_scale=1.25 expansion are applied.
  K. evaluate()'s degenerate-vs-normal subgroup breakdown (added after a
     real-data audit found >55% of masks have a FINAL crop covering most of
     the image): grouping is by roi_crop_area_ratio (NOT the raw bbox ratio
     -- see J), n_roi_degenerate + n_roi_normal reconciles with
     roi_available_fraction, subgroup membership follows
     --roi-degenerate-threshold correctly, and an empty subgroup reports NaN
     rather than crashing -- all without altering roi_available_fraction,
     any prediction, or the model itself (evaluation-only).
"""
from __future__ import annotations

import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_loader import SkinLesionDataset, lesion_roi_box, roi_image_to_tensor, make_dataloader  # noqa: E402
from models.cnn_vig_hybrid import CNNViGHybrid, CNNViGHybridConfig  # noqa: E402
from train_cnn_vig_hybrid import (  # noqa: E402
    data_config, build_joint_optimizer_and_scheduler, assert_joint_optimizer_invariants, evaluate)

PASS, FAIL = [], []


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASS if condition else FAIL).append(name)
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


NUM_CLASSES = 3


class Args:
    image_dir = ""
    label_col = "label"; image_id_col = "image"
    age_col = "age_approx"; sex_col = "sex"
    mask_col = "mask_path"; mask_dir = None
    mask_quality_col = "mask_quality"
    img_size = 320
    ignore_mask_qc = True
    mask_mode = "prob_geom_quality_roi_dual"
    roi_scale = 1.25


# ---------------------------------------------------------------------------
# A + B: gate-zero exactness for EVERY independent way a_QC*q*g_zoom can be
# zero (init/gamma=0, roi_available=False, QC fail, crop_area_ratio=1), plus
# a positive control proving the gate does NOT just always return zero.
# ---------------------------------------------------------------------------
print("=" * 70)
print("A/B: ROI gate-zero exactness (init, roi_available, QC-fail, full-image crop) + positive control")
print("=" * 70)

torch.manual_seed(0)
cfg = CNNViGHybridConfig(num_classes=NUM_CLASSES, mask_mode="prob_geom_quality_roi_dual")
model = CNNViGHybrid(cfg, pretrained=False)
model.eval()

batch = 4
image = torch.randn(batch, 3, cfg.img_size, cfg.img_size)
roi_image = torch.randn(batch, 3, cfg.img_size, cfg.img_size)
lesion_mask = torch.zeros(batch, 1, cfg.img_size, cfg.img_size)
mask_available = torch.ones(batch, dtype=torch.bool)
mask_quality = torch.tensor([1.0, 0.7, 0.3, 0.9])  # kept >0 throughout -- these tests isolate a_QC/g_zoom, not q
mask_quality_missing = torch.zeros(batch, dtype=torch.bool)
roi_available_all = torch.ones(batch, dtype=torch.bool)
roi_available_none = torch.zeros(batch, dtype=torch.bool)
qc_pass_all = torch.ones(batch, dtype=torch.bool)
qc_pass_none = torch.zeros(batch, dtype=torch.bool)
crop_ratio_real_zoom = torch.tensor([0.25, 0.5, 0.36, 0.16])   # all < 1 -> g_zoom > 0 for every row
crop_ratio_full_image = torch.ones(batch)                      # == 1.0 exactly -> g_zoom == 0 exactly
crop_ratio_nan = torch.full((batch,), float("nan"))            # what data_loader.py actually produces when roi_available=False

def call(roi_avail, qc_pass, crop_ratio):
    with torch.no_grad():
        return model(image, lesion_masks=lesion_mask, mask_available=mask_available,
                    mask_quality=mask_quality, mask_quality_missing=mask_quality_missing,
                    roi_image=roi_image, roi_available=roi_avail, mask_qc_pass=qc_pass,
                    roi_crop_area_ratio=crop_ratio)

out_init = call(roi_available_all, qc_pass_all, crop_ratio_real_zoom)
check("roi_gamma is exactly 0 at construction",
     bool(torch.equal(out_init["roi_gamma"], torch.zeros(NUM_CLASSES))))
check("A: final logits == existing logits exactly at init, even with roi_available=1, "
     "qc_pass=1 and a real (<1) crop_area_ratio (gamma=0 alone must be enough)",
     bool(torch.equal(out_init["logits"], out_init["existing_logits"])))

# Perturb the gate away from zero -- otherwise every check below would
# trivially hold because gamma is zero, not because a_QC/g_zoom gates
# anything. This is the ONLY parameter mutated for the rest of this section.
with torch.no_grad():
    model.roi_fusion_logit.fill_(2.5)
gamma_nonzero = model.roi_gate_bound_value * torch.tanh(model.roi_fusion_logit)
check("sanity: roi_gamma is now non-zero after perturbation",
     bool((gamma_nonzero.abs() > 1e-3).all()))

out_positive = call(roi_available_all, qc_pass_all, crop_ratio_real_zoom)
check("positive control: roi_available=1, qc_pass=1, crop_area_ratio<1, gamma!=0 "
     "-> final logits DO differ from existing (the gate is not just always zero)",
     not bool(torch.equal(out_positive["logits"], out_positive["existing_logits"])))

out_no_avail = call(roi_available_none, qc_pass_all, crop_ratio_nan)
check("B1: roi_available=0 forces final logits == existing logits exactly, even with "
     "qc_pass=1 and gamma != 0 (crop_area_ratio is NaN here, matching data_loader.py's "
     "actual output for a missing ROI -- must not poison the result)",
     bool(torch.equal(out_no_avail["logits"], out_no_avail["existing_logits"])))
check("B1: out['logits'] contains no NaN despite crop_area_ratio being NaN",
     not bool(torch.isnan(out_no_avail["logits"]).any()))

out_qc_fail = call(roi_available_all, qc_pass_none, crop_ratio_real_zoom)
check("B2: mask_qc_pass=0 (QC fail) forces final logits == existing logits exactly, even "
     "with roi_available=1, a real (<1) crop_area_ratio, and gamma != 0",
     bool(torch.equal(out_qc_fail["logits"], out_qc_fail["existing_logits"])))

out_full_crop = call(roi_available_all, qc_pass_all, crop_ratio_full_image)
check("B3: crop_area_ratio=1.0 (g_zoom=0) forces final logits == existing logits exactly, "
     "even with roi_available=1, qc_pass=1, and gamma != 0",
     bool(torch.equal(out_full_crop["logits"], out_full_crop["existing_logits"])))
check("B3: roi_zoom_gate is exactly 0 when crop_area_ratio is exactly 1.0",
     bool(torch.equal(out_full_crop["roi_zoom_gate"], torch.zeros(batch))))

check("B: existing_logits itself is identical across all four calls above (never gated)",
     bool(torch.equal(out_no_avail["existing_logits"], out_qc_fail["existing_logits"]))
     and bool(torch.equal(out_qc_fail["existing_logits"], out_full_crop["existing_logits"])))

# g_zoom formula correctness: g_zoom = 1 - sqrt(clamp(r, 0, 1)).
g_zoom_check = call(roi_available_all, qc_pass_all,
                    torch.tensor([1.0, 0.25, 0.0, 0.64]))["roi_zoom_gate"]
expected_g_zoom = torch.tensor([0.0, 0.5, 1.0, 0.2])
check("g_zoom == 1-sqrt(r) for r in {1.0, 0.25, 0.0, 0.64} -> {0.0, 0.5, 1.0, 0.2}",
     bool(torch.allclose(g_zoom_check, expected_g_zoom, atol=1e-6)))


# ---------------------------------------------------------------------------
# D: no second ResNet50
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("D: no second ResNet50 -- roi_dual adds exactly num_classes parameters")
print("=" * 70)

torch.manual_seed(0)
cfg_plain = CNNViGHybridConfig(num_classes=NUM_CLASSES, mask_mode="prob_geom_quality_residual")
model_plain = CNNViGHybrid(cfg_plain, pretrained=False)
model_plain.eval()  # BatchNorm must not be left in training mode (batch stats vs. running stats)
n_params_plain = sum(p.numel() for p in model_plain.parameters())
n_params_roi = sum(p.numel() for p in model.parameters())
check(f"roi_dual has exactly {NUM_CLASSES} more parameters than plain prob_geom_quality_residual "
     f"(plain={n_params_plain}, roi_dual={n_params_roi}, diff={n_params_roi - n_params_plain})",
     n_params_roi - n_params_plain == NUM_CLASSES)
check("model has exactly one stem/layer1-4 backbone (roi_dual model itself, not a second instance)",
     not hasattr(model, "features_roi") and not hasattr(model, "stem2"))


# ---------------------------------------------------------------------------
# E: ROI never reaches the graph/ViG branch
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("E: ROI image has zero effect on cnn_logits / existing_logits / vig_logits / node_embeddings")
print("=" * 70)

torch.manual_seed(0)
cfg_e = CNNViGHybridConfig(num_classes=NUM_CLASSES, mask_mode="prob_geom_quality_roi_dual")
model_e = CNNViGHybrid(cfg_e, pretrained=False)
model_e.eval()
with torch.no_grad():
    model_e.roi_fusion_logit.fill_(2.5)  # non-zero gate, so a leak would actually show up in out["logits"]

roi_a = torch.randn(batch, 3, cfg.img_size, cfg.img_size)
roi_b = torch.randn(batch, 3, cfg.img_size, cfg.img_size)
check("sanity: roi_a and roi_b are actually different tensors", not torch.equal(roi_a, roi_b))

with torch.no_grad():
    out_a = model_e(image, lesion_masks=lesion_mask, mask_available=mask_available,
                    mask_quality=mask_quality, mask_quality_missing=mask_quality_missing,
                    roi_image=roi_a, roi_available=roi_available_all,
                    mask_qc_pass=qc_pass_all, roi_crop_area_ratio=crop_ratio_real_zoom)
    out_b = model_e(image, lesion_masks=lesion_mask, mask_available=mask_available,
                    mask_quality=mask_quality, mask_quality_missing=mask_quality_missing,
                    roi_image=roi_b, roi_available=roi_available_all,
                    mask_qc_pass=qc_pass_all, roi_crop_area_ratio=crop_ratio_real_zoom)

check("E: cnn_logits identical regardless of roi_image", bool(torch.equal(out_a["cnn_logits"], out_b["cnn_logits"])))
check("E: existing_logits identical regardless of roi_image",
     bool(torch.equal(out_a["existing_logits"], out_b["existing_logits"])))
check("E: vig_logits identical regardless of roi_image", bool(torch.equal(out_a["vig_logits"], out_b["vig_logits"])))
check("E: node_embeddings identical regardless of roi_image",
     bool(torch.equal(out_a["node_embeddings"], out_b["node_embeddings"])))
check("E: roi_logits DO differ between roi_a and roi_b (the ROI path is actually live, not dead code)",
     not bool(torch.equal(out_a["roi_logits"], out_b["roi_logits"])))
check("E: final logits DO differ between roi_a and roi_b (gate is non-zero and wired to out['logits'])",
     not bool(torch.equal(out_a["logits"], out_b["logits"])))

# Graph topology itself (not just post-ViG node_embeddings): identical
# weights (same seed, same underlying graph_mask_mode="prob_geom_quality_
# residual" either way) must produce a bit-identical edge_index whether the
# model is wrapped as roi_dual or not -- roi_dual changes nothing about how
# the graph is built.
with torch.no_grad():
    fmap_plain = model_plain.features(image)
    batch_plain = model_plain.graph_builder(
        image, mask_available=mask_available, mask_quality=mask_quality,
        mask_quality_missing=mask_quality_missing, feature_map=fmap_plain)
    fmap_e = model_e.features(image)
    batch_e = model_e.graph_builder(
        image, mask_available=mask_available, mask_quality=mask_quality,
        mask_quality_missing=mask_quality_missing, feature_map=fmap_e)
check("E: graph_builder edge_index identical between plain prob_geom_quality_residual and roi_dual "
     "(same seed, same visual features)",
     bool(torch.equal(batch_plain.edge_index, batch_e.edge_index)))
check("E: graph_builder node features (x) identical between the two",
     bool(torch.equal(batch_plain.x, batch_e.x)))


# ---------------------------------------------------------------------------
# C + F + G: on-disk pipeline tests (synthetic files)
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("C/F/G: dataset-level tests (full-image tensor identity, crop-before-resize, missing mask)")
print("=" * 70)

root = Path(tempfile.mkdtemp(prefix="roi_dual_view_"))
try:
    img_dir, mask_dir = root / "images", root / "masks"
    img_dir.mkdir(); mask_dir.mkdir()
    rng = np.random.RandomState(0)

    # --- C: full-image tensor identity, include_roi False vs True ---------
    small_w, small_h = 320, 320
    rows = []
    for i in range(3):
        image_id = f"small{i:03d}"
        Image.fromarray(rng.randint(0, 255, (small_h, small_w, 3), dtype=np.uint8)).save(
            img_dir / f"{image_id}.jpg", quality=100)
        mask = np.zeros((small_h, small_w), dtype=np.uint8)
        mask[80 + i * 10:220 + i * 10, 80:220] = 255
        Image.fromarray(mask).save(mask_dir / f"{image_id}_mask.png")
        rows.append({"image": image_id, "label": ["MEL", "NV", "BCC"][i], "sex": "female",
                    "age_approx": 40 + i, "mask_path": str(mask_dir / f"{image_id}_mask.png"),
                    "mask_quality": 0.8})
    df = pd.DataFrame(rows)
    csv_path = root / "train_small.csv"; df.to_csv(csv_path, index=False)

    Args.image_dir = str(img_dir)
    Args.mask_mode = "none"
    ds_none = SkinLesionDataset(data_config(str(csv_path), Args, augment=False))
    Args.mask_mode = "prob_geom_quality_roi_dual"
    ds_roi = SkinLesionDataset(data_config(str(csv_path), Args, augment=False))

    all_equal_image = all(torch.equal(ds_none[i]["image"], ds_roi[i]["image"]) for i in range(3))
    check("C: full-image RGB tensor identical whether include_roi is False or True",
         all_equal_image)
    all_equal_mask = all(torch.equal(ds_none[i]["lesion_mask"], ds_roi[i]["lesion_mask"]) for i in range(3))
    check("C: lesion_mask tensor also unaffected by include_roi", all_equal_mask)
    check("C: include_roi=True dataset actually reports roi_available=True for these rows",
         all(bool(ds_roi[i]["roi_available"]) for i in range(3)))
    check("C: include_roi=False dataset reports roi_available=False (placeholder only)",
         all(not bool(ds_none[i]["roi_available"]) for i in range(3)))

    # --- F: crop happens at ORIGINAL resolution before the img_size resize -
    big_w, big_h = 800, 600
    big_image_id = "big000"
    big_arr = rng.randint(0, 255, (big_h, big_w, 3), dtype=np.uint8)
    Image.fromarray(big_arr).save(img_dir / f"{big_image_id}.jpg", quality=100)
    big_mask = np.zeros((big_h, big_w), dtype=np.uint8)
    # Small (40x40) lesion, well inside the image -- side = 1.25*40 = 50,
    # nowhere near clamped by the image border.
    big_mask[280:320, 380:420] = 255
    Image.fromarray(big_mask).save(mask_dir / f"{big_image_id}_mask.png")
    big_row = pd.DataFrame([{"image": big_image_id, "label": "MEL", "sex": "female",
                             "age_approx": 50, "mask_path": str(mask_dir / f"{big_image_id}_mask.png"),
                             "mask_quality": 0.9}])
    big_csv = root / "train_big.csv"; big_row.to_csv(big_csv, index=False)
    Args.mask_mode = "prob_geom_quality_roi_dual"
    ds_big = SkinLesionDataset(data_config(str(big_csv), Args, augment=False))
    sample = ds_big[0]
    check("F: big-image row reports roi_available=True", bool(sample["roi_available"]))

    # Correct order: box computed on the mask AT ITS OWN (800x600) resolution,
    # crop from the ORIGINAL (800x600) image, resize the crop ONCE to img_size.
    original_image = Image.open(img_dir / f"{big_image_id}.jpg").convert("RGB")
    check("F: original on-disk image is still at native 800x600 resolution",
         original_image.size == (big_w, big_h))
    box = lesion_roi_box(big_mask > 127, Args.roi_scale, big_w, big_h)
    # The lesion sits at x in [380,420) of an 800-wide image, so its box's
    # left edge (~375) lies PAST img_size (320) -- a coordinate that could
    # not exist at all if the box had been computed in the resized 320x320
    # space instead of the native 800x600 one.
    check("F: lesion_roi_box was computed against the ORIGINAL width/height (800x600), not img_size",
         box is not None and box[0] >= cfg.img_size and box[2] <= big_w and box[3] <= big_h)
    expected_tensor = roi_image_to_tensor(original_image.crop(box), Args.img_size)
    check("F: dataset's roi_image == manual crop-original-then-resize-once computation",
         bool(torch.equal(sample["roi_image"], expected_tensor)))

    # Forbidden order: resize the full image down to img_size FIRST, locate
    # the (rescaled) box in that smaller image, crop, then resize again.
    resized_image = original_image.resize((Args.img_size, Args.img_size), Image.BILINEAR)
    resized_mask_arr = np.array(Image.fromarray(big_mask).resize(
        (Args.img_size, Args.img_size), Image.NEAREST)) > 127
    box_wrong = lesion_roi_box(resized_mask_arr, Args.roi_scale, Args.img_size, Args.img_size)
    wrong_tensor = roi_image_to_tensor(resized_image.crop(box_wrong), Args.img_size)
    check("F: dataset's roi_image is DIFFERENT from the forbidden resize-then-crop-then-resize-again order",
         not bool(torch.equal(sample["roi_image"], wrong_tensor)))

    # --- J: roi_bbox_area_ratio (raw) vs roi_crop_area_ratio (FINAL crop) --
    ys_big, xs_big = np.nonzero(big_mask > 127)
    raw_bbox_w = int(xs_big.max()) - int(xs_big.min()) + 1
    raw_bbox_h = int(ys_big.max()) - int(ys_big.min()) + 1
    expected_bbox_ratio = (raw_bbox_w * raw_bbox_h) / float(big_w * big_h)
    expected_crop_ratio = ((box[2] - box[0]) * (box[3] - box[1])) / float(big_w * big_h)
    expected_magnification = 1.0 / math.sqrt(expected_crop_ratio)
    check("J: roi_bbox_area_ratio matches a manual raw-bbox/image-area computation",
         abs(float(sample["roi_bbox_area_ratio"]) - expected_bbox_ratio) < 1e-9)
    check("J: roi_crop_area_ratio matches a manual FINAL-crop/image-area computation "
         "(using the same box lesion_roi_box returned)",
         abs(float(sample["roi_crop_area_ratio"]) - expected_crop_ratio) < 1e-9)
    check("J: roi_bbox_area_ratio uses the RAW bbox, not the roi_scale-expanded crop box "
         "(the two differ here, since roi_scale=1.25 != 1.0)",
         abs(expected_bbox_ratio - expected_crop_ratio) > 1e-9)
    check("J: roi_magnification == 1/sqrt(roi_crop_area_ratio)",
         abs(float(sample["roi_magnification"]) - expected_magnification) < 1e-6)

    # --- J: bbox modest but FINAL crop degenerate (square + 1.25x expansion
    # alone pushes an unremarkable bbox into a near-full-image crop) -------
    mod_w = mod_h = 200
    mod_image_id = "modest_bbox_degenerate_crop"
    Image.fromarray(rng.randint(0, 255, (mod_h, mod_w, 3), dtype=np.uint8)).save(
        img_dir / f"{mod_image_id}.jpg", quality=100)
    mod_mask = np.zeros((mod_h, mod_w), dtype=np.uint8)
    # 150x40 bbox in a 200x200 image: bbox_ratio = 6000/40000 = 0.15 (well
    # under 0.8) but square_side=150 -> scaled_side=1.25*150=187.5 ->
    # scaled_ratio = 187.5^2/40000 ~= 0.879 (over 0.8), and this box does not
    # need boundary clamping (187.5 < 200, centered), so the actual crop_ratio
    # matches the unclamped scaled_ratio almost exactly.
    mod_mask[80:120, 25:175] = 255
    Image.fromarray(mod_mask).save(mask_dir / f"{mod_image_id}_mask.png")
    mod_row = pd.DataFrame([{"image": mod_image_id, "label": "MEL", "sex": "female",
                             "age_approx": 50,
                             "mask_path": str(mask_dir / f"{mod_image_id}_mask.png"),
                             "mask_quality": 0.9}])
    mod_csv = root / "train_modest.csv"; mod_row.to_csv(mod_csv, index=False)
    ds_mod = SkinLesionDataset(data_config(str(mod_csv), Args, augment=False))
    mod_sample = ds_mod[0]
    check("J: modest-bbox case -- roi_bbox_area_ratio < 0.8 (bbox itself is NOT degenerate)",
         float(mod_sample["roi_bbox_area_ratio"]) < 0.8)
    check("J: modest-bbox case -- roi_crop_area_ratio >= 0.8 (the FINAL crop IS degenerate, "
         "purely from square conversion + roi_scale=1.25 expansion)",
         float(mod_sample["roi_crop_area_ratio"]) >= 0.8)
    check("J: modest-bbox case -- roi_magnification is close to 1.0 (little real zoom, despite "
         "the raw bbox looking modest)",
         abs(float(mod_sample["roi_magnification"]) - 1.0) < 0.15)

    # --- J: magnification sanity at the other extreme (a small, tight lesion
    # in a large image really is magnified) ---------------------------------
    check("J: small-lesion-in-large-image case (train_big.csv's own ISIC-like case) has "
         "roi_magnification > 1 (real zoom)",
         float(sample["roi_magnification"]) > 1.0)

    # --- G: missing / degenerate mask must not crash ----------------------
    missing_id = "missing000"
    Image.fromarray(rng.randint(0, 255, (small_h, small_w, 3), dtype=np.uint8)).save(
        img_dir / f"{missing_id}.jpg", quality=100)
    zero_id = "zeromask000"
    Image.fromarray(rng.randint(0, 255, (small_h, small_w, 3), dtype=np.uint8)).save(
        img_dir / f"{zero_id}.jpg", quality=100)
    Image.fromarray(np.zeros((small_h, small_w), dtype=np.uint8)).save(
        mask_dir / f"{zero_id}_mask.png")
    gap_rows = pd.DataFrame([
        {"image": missing_id, "label": "MEL", "sex": "female", "age_approx": 50,
         "mask_path": str(mask_dir / "does_not_exist_mask.png"), "mask_quality": None},
        {"image": zero_id, "label": "MEL", "sex": "female", "age_approx": 50,
         "mask_path": str(mask_dir / f"{zero_id}_mask.png"), "mask_quality": None},
    ])
    gap_csv = root / "train_gap.csv"; gap_rows.to_csv(gap_csv, index=False)
    ds_gap = SkinLesionDataset(data_config(str(gap_csv), Args, augment=False))
    try:
        s_missing = ds_gap[0]
        s_zero = ds_gap[1]
        no_crash = True
    except Exception as exc:  # noqa: BLE001
        no_crash = False
        print(f"    EXCEPTION: {exc!r}")
    check("G: missing mask file and all-zero mask do not raise", no_crash)
    if no_crash:
        check("G: missing-mask row has roi_available=False", not bool(s_missing["roi_available"]))
        check("G: all-zero-mask row has roi_available=False", not bool(s_zero["roi_available"]))
        check("G: both still produce a correctly-shaped roi_image placeholder",
             s_missing["roi_image"].shape == (3, Args.img_size, Args.img_size)
             and s_zero["roi_image"].shape == (3, Args.img_size, Args.img_size))
        for field in ("roi_bbox_area_ratio", "roi_crop_area_ratio", "roi_magnification"):
            check(f"J: missing-mask row has {field} == NaN", bool(torch.isnan(s_missing[field])))
            check(f"J: all-zero-mask row also has {field} == NaN", bool(torch.isnan(s_zero[field])))

finally:
    shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# M: mask_qc_pass reuses the EXISTING QC verdict, independent of
# ignore_mask_qc (a QC-failing mask is still loaded for prob_geom_quality_
# roi_dual, but must not be trusted as a localisation instruction)
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("M: mask_qc_pass reuses the existing mask_available QC column, independent of ignore_mask_qc")
print("=" * 70)

root_m = Path(tempfile.mkdtemp(prefix="roi_dual_view_qc_"))
try:
    img_dir_m, mask_dir_m = root_m / "images", root_m / "masks"
    img_dir_m.mkdir(); mask_dir_m.mkdir()
    rng_m = np.random.RandomState(2)
    # The SAME image and mask content for all three rows -- only the QC
    # verdict column differs -- so any roi_image difference between rows can
    # only come from mask_qc_pass, not from different underlying pixels.
    shared_image = rng_m.randint(0, 255, (320, 320, 3), dtype=np.uint8)
    shared_mask = np.zeros((320, 320), dtype=np.uint8)
    shared_mask[100:200, 100:200] = 255
    rows_m = []
    for image_id, qc_verdict in (("qc_pass_row", True), ("qc_fail_row", False), ("qc_unknown_row", None)):
        Image.fromarray(shared_image).save(img_dir_m / f"{image_id}.jpg", quality=100)
        Image.fromarray(shared_mask).save(mask_dir_m / f"{image_id}_mask.png")
        rows_m.append({"image": image_id, "label": "MEL", "sex": "female", "age_approx": 40,
                       "mask_path": str(mask_dir_m / f"{image_id}_mask.png"),
                       "mask_quality": 0.9, "mask_available": qc_verdict})
    csv_m = root_m / "train_qc.csv"; pd.DataFrame(rows_m).to_csv(csv_m, index=False)

    Args.image_dir = str(img_dir_m)
    Args.mask_mode = "prob_geom_quality_roi_dual"  # implies ignore_mask_qc=True in the real CLI
    Args.ignore_mask_qc = True
    ds_m = SkinLesionDataset(data_config(str(csv_m), Args, augment=False))
    s_pass, s_fail, s_unknown = ds_m[0], ds_m[1], ds_m[2]

    check("M: QC-pass row has mask_qc_pass=True", bool(s_pass["mask_qc_pass"]))
    check("M: QC-fail row has mask_qc_pass=False", not bool(s_fail["mask_qc_pass"]))
    check("M: QC-unknown (blank) row defaults to mask_qc_pass=True (permissive -- same "
         "convention as _qc_disallows_mask elsewhere: no opinion does not disallow)",
         bool(s_unknown["mask_qc_pass"]))
    check("M: under ignore_mask_qc=True, the QC-FAILING row's mask is still LOADED "
         "(roi_available=True) despite mask_qc_pass=False -- these are independent signals",
         bool(s_fail["roi_available"]))
    check("M: the QC-passing row also has roi_available=True (same real mask geometry)",
         bool(s_pass["roi_available"]))
    check("M: roi_image tensors are identical for the QC-pass and QC-fail rows (mask_qc_pass "
         "affects only the model-side fusion gate, never what data_loader.py crops)",
         bool(torch.equal(s_pass["roi_image"], s_fail["roi_image"])))
finally:
    shutil.rmtree(root_m, ignore_errors=True)


# ---------------------------------------------------------------------------
# K: evaluate()'s degenerate-vs-normal subgroup breakdown
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("K: evaluate()'s degenerate-vs-normal ROI subgroup breakdown (evaluation-only)")
print("=" * 70)

root_k = Path(tempfile.mkdtemp(prefix="roi_dual_view_eval_"))
try:
    img_dir_k, mask_dir_k = root_k / "images", root_k / "masks"
    img_dir_k.mkdir(); mask_dir_k.mkdir()
    rng_k = np.random.RandomState(1)
    img_wh = 320
    threshold = 0.8

    def make_row(image_id: str, box_side: int) -> dict:
        Image.fromarray(rng_k.randint(0, 255, (img_wh, img_wh, 3), dtype=np.uint8)).save(
            img_dir_k / f"{image_id}.jpg", quality=100)
        mask = np.zeros((img_wh, img_wh), dtype=np.uint8)
        start = (img_wh - box_side) // 2
        mask[start:start + box_side, start:start + box_side] = 255
        Image.fromarray(mask).save(mask_dir_k / f"{image_id}_mask.png")
        return {"image": image_id, "sex": "female", "age_approx": 40,
                "mask_path": str(mask_dir_k / f"{image_id}_mask.png"), "mask_quality": 0.9}

    labels3 = ["MEL", "NV", "BCC"]
    # 6 rows: 3 "normal" (40x40 box, area ratio ~0.0156, well under threshold)
    # and 3 "degenerate" (300x300 box, area ratio ~0.879, over threshold).
    rows_k = []
    for i, lab in enumerate(labels3):
        r = make_row(f"norm{i}", 40); r["label"] = lab; rows_k.append(r)
        r2 = make_row(f"degen{i}", 300); r2["label"] = lab; rows_k.append(r2)
    csv_k = root_k / "val.csv"; pd.DataFrame(rows_k).to_csv(csv_k, index=False)

    Args.image_dir = str(img_dir_k)
    Args.mask_mode = "prob_geom_quality_roi_dual"
    ds_k = SkinLesionDataset(data_config(str(csv_k), Args, augment=False))
    loader_k = make_dataloader(ds_k, 6, 0, sampling_mode="natural", shuffle=False)

    torch.manual_seed(0)
    cfg_k = CNNViGHybridConfig(num_classes=3, mask_mode="prob_geom_quality_roi_dual")
    model_k = CNNViGHybrid(cfg_k, pretrained=False)
    result_k = evaluate(loader_k, model_k, torch.device("cpu"), 3,
                        use_roi=True, roi_degenerate_threshold=threshold)

    check("K: roi_available_fraction is 1.0 (every row here has a real mask)",
         abs(result_k.get("roi_available_fraction", 0.0) - 1.0) < 1e-9)
    check("K: n_roi_degenerate + n_roi_normal == total rows (6)",
         result_k["n_roi_degenerate"] + result_k["n_roi_normal"] == 6)
    check("K: n_roi_degenerate == 3 (the three 300x300-box rows)",
         result_k["n_roi_degenerate"] == 3)
    check("K: n_roi_normal == 3 (the three 40x40-box rows)",
         result_k["n_roi_normal"] == 3)
    for key in ("fused_macro_f1_degenerate_roi", "existing_macro_f1_degenerate_roi",
               "delta_roi_degenerate", "fused_macro_f1_normal_roi",
               "existing_macro_f1_normal_roi", "delta_roi_normal"):
        check(f"K: {key} is a finite number (non-empty subgroup)", not np.isnan(result_k[key]))

    # Empty-subgroup case: an all-"normal" val set must report the
    # degenerate subgroup as NaN, not crash or silently omit the keys.
    rows_all_normal = []
    for i in range(3):
        r = make_row(f"allnorm{i}", 40); r["label"] = labels3[i]; rows_all_normal.append(r)
    csv_an = root_k / "val_all_normal.csv"; pd.DataFrame(rows_all_normal).to_csv(csv_an, index=False)
    ds_an = SkinLesionDataset(data_config(str(csv_an), Args, augment=False))
    loader_an = make_dataloader(ds_an, 3, 0, sampling_mode="natural", shuffle=False)
    result_an = evaluate(loader_an, model_k, torch.device("cpu"), 3,
                         use_roi=True, roi_degenerate_threshold=threshold)
    check("K: all-normal val set -> n_roi_degenerate == 0",
         result_an["n_roi_degenerate"] == 0)
    check("K: all-normal val set -> degenerate subgroup metrics are NaN, not a crash",
         np.isnan(result_an["fused_macro_f1_degenerate_roi"])
         and np.isnan(result_an["delta_roi_degenerate"]))
    check("K: all-normal val set -> normal subgroup metrics are still finite",
         not np.isnan(result_an["delta_roi_normal"]))
finally:
    shutil.rmtree(root_k, ignore_errors=True)


# ---------------------------------------------------------------------------
# H: roi_fusion_logit has a real optimizer group (joint phase)
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("H: roi_fusion_logit has its own optimizer group (regression: it previously had none)")
print("=" * 70)

class JointArgs:
    freeze_layer4 = True
    epochs = 4
    vig_warmup_epochs = 2
    joint_warmup_epochs = 1

torch.manual_seed(0)
cfg_h = CNNViGHybridConfig(num_classes=NUM_CLASSES, mask_mode="prob_geom_quality_roi_dual")
model_h = CNNViGHybrid(cfg_h, pretrained=False)
opt_h, _ = build_joint_optimizer_and_scheduler(model_h, JointArgs)
by_name_h = {g["name"]: g for g in opt_h.param_groups}
check("H: build_joint_optimizer_and_scheduler creates a non-empty roi_fusion_gate group",
     "roi_fusion_gate" in by_name_h and len(by_name_h["roi_fusion_gate"]["params"]) > 0)
check("H: roi_fusion_gate group's param IS model.roi_fusion_logit (not a copy)",
     by_name_h.get("roi_fusion_gate", {}).get("params", [None])[0] is model_h.roi_fusion_logit)

def raises(fn) -> bool:
    try:
        fn()
        return False
    except AssertionError:
        return True

check("H: assert_joint_optimizer_invariants(..., require_roi_gate=True) passes for a real roi_dual optimizer",
     not raises(lambda: assert_joint_optimizer_invariants(opt_h, True, require_roi_gate=True)))

# Negative control: the guard must actually fire when the group is missing,
# not just happen to pass on already-correct code (same style as
# scripts/test_freeze_layer4_phases.py).
from torch.optim import AdamW as _AdamW  # noqa: E402
broken_groups = [g for g in opt_h.param_groups if g["name"] != "roi_fusion_gate"]
opt_broken = _AdamW(broken_groups)
check("H: assert_joint_optimizer_invariants(..., require_roi_gate=True) RAISES when the "
     "roi_fusion_gate group is missing (negative control)",
     raises(lambda: assert_joint_optimizer_invariants(opt_broken, True, require_roi_gate=True)))
check("H: assert_joint_optimizer_invariants(..., require_roi_gate=False) does not require the "
     "group at all (default -- every other mask_mode)",
     not raises(lambda: assert_joint_optimizer_invariants(opt_broken, True, require_roi_gate=False)))


# ---------------------------------------------------------------------------
# I: a NaN in mask_quality (existing data_loader.py fallback quirk) must not
# poison the ROI delta via avail * q when avail=0 for that row
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("I: NaN in mask_quality does not poison out['logits'] when roi_available=0 for that row")
print("=" * 70)

torch.manual_seed(0)
cfg_i = CNNViGHybridConfig(num_classes=NUM_CLASSES, mask_mode="prob_geom_quality_roi_dual")
model_i = CNNViGHybrid(cfg_i, pretrained=False)
model_i.eval()
with torch.no_grad():
    model_i.roi_fusion_logit.fill_(1.0)  # non-zero gate -- a real leak would show up as NaN in logits

b = 3
image_i = torch.randn(b, 3, cfg_i.img_size, cfg_i.img_size)
roi_image_i = torch.randn(b, 3, cfg_i.img_size, cfg_i.img_size)
lesion_mask_i = torch.zeros(b, 1, cfg_i.img_size, cfg_i.img_size)
mask_available_i = torch.tensor([False, True, True])
# Row 0: no mask at all -> mask_quality AND roi_crop_area_ratio are both NaN
# (the data_loader.py quirk/convention this regression test exists for),
# roi_available correctly 0 for the same row. Rows 1-2 have a real mask, QC
# pass, and a real (<1) crop ratio, so a leak on row 0 would show up as a
# non-zero (or NaN) contribution there despite being gated on every axis.
mask_quality_i = torch.tensor([float("nan"), 0.5, 0.9])
mask_quality_missing_i = torch.tensor([True, False, False])
roi_available_i = torch.tensor([False, True, True])
mask_qc_pass_i = torch.tensor([False, True, True])
roi_crop_area_ratio_i = torch.tensor([float("nan"), 0.4, 0.6])

with torch.no_grad():
    out_i = model_i(image_i, lesion_masks=lesion_mask_i, mask_available=mask_available_i,
                    mask_quality=mask_quality_i, mask_quality_missing=mask_quality_missing_i,
                    roi_image=roi_image_i, roi_available=roi_available_i,
                    mask_qc_pass=mask_qc_pass_i, roi_crop_area_ratio=roi_crop_area_ratio_i)
check("I: sanity -- mask_quality really does contain a NaN in this test",
     bool(torch.isnan(mask_quality_i).any()))
check("I: out['logits'] contains no NaN despite mask_quality having a NaN on an avail=0 row",
     not bool(torch.isnan(out_i["logits"]).any()))
check("I: out['roi_delta'] contains no NaN either",
     not bool(torch.isnan(out_i["roi_delta"]).any()))
check("I: the NaN row's delta is exactly zero (gated by roi_available, not by mask_quality)",
     bool(torch.equal(out_i["roi_delta"][0], torch.zeros(NUM_CLASSES))))
check("I: positive control -- rows 1-2 (qc_pass, real mask, crop_ratio<1, gamma!=0) DO get a "
     "non-zero delta (the gate isn't just always zero)",
     bool((out_i["roi_delta"][1:].abs() > 0).any()))


print()
print("=" * 70)
print(f"SUMMARY: {len(PASS)} passed, {len(FAIL)} failed")
print("=" * 70)
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
