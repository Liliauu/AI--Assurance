"""Verification suite for graph_builder.py's mask_mode="prob_geom_residual" /
"prob_geom_quality_residual" (the [p, d, u] geometric residual family):
p/u range invariants [A-B], signed-distance range/finiteness/sign convention
[C-D], missing-mask and zero-init exactness [E-F], the quality ablation
[G], unchanged KNN topology and node_projector input [H, L], empty/full
masks never producing NaN/Inf [I], the p/p+d/p+d+u ablation switch not
duplicating code [J], and that legacy modes plus raw_residual/soft_residual
are untouched by this family's existence [K]. A second section (M) checks
the full data_loader.py -> CNNViGHybrid pipeline: probability maps stay
continuous (bilinear, never thresholded) and byte-identical CNN input across
every mask mode, including the two new ones.

No cluster/GPU/real images needed for the tensor-level checks (A-L);
synthetic tensors and a few tiny on-disk PNGs for the pipeline check (M).

    python scripts/test_prob_geom_mask_mode.py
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
from graph_builder import GraphBuildConfig, GraphBuilder  # noqa: E402
from data_loader import SkinLesionDataset, prob_map_to_tensor  # noqa: E402
from models.cnn_vig_hybrid import CNNViGHybrid, CNNViGHybridConfig  # noqa: E402
from train_cnn_vig_hybrid import data_config  # noqa: E402

PASS, FAIL = [], []


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASS if condition else FAIL).append(name)
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def base_config(**overrides) -> GraphBuildConfig:
    cfg = dict(
        backbone="resnet50", build_backbone=False, external_feature_dim=2048,
        external_source_hw=(10, 10), feature_stage="layer4", input_size=320,
        visual_token_mode="auto", knn_feature_source="visual", grid_size=10,
        knn_k=4, node_dim=64, clinical_dim=0, node_mode="grid", edge_mode="spatial_knn",
        include_node_position=True, include_region_type=True,
    )
    cfg.update(overrides)
    return GraphBuildConfig(**cfg)


def synthetic_inputs(batch=2, seed=0):
    torch.manual_seed(seed)
    fmap = torch.randn(batch, 2048, 10, 10)
    images = torch.zeros(batch, 3, 320, 320)  # unused in grid mode
    return images, fmap


print("=" * 70)
print("A: soft lesion probability p_i in [0, 1]")
print("=" * 70)
images, fmap = synthetic_inputs(batch=4)
prob = torch.rand(4, 1, 320, 320)
mask_available = torch.ones(4)
prob_available = torch.ones(4)

torch.manual_seed(1)
gb = GraphBuilder(base_config(mask_mode="prob_geom_residual"))
feats, avail = gb._geometric_mask_features(prob, prob_available, None, mask_available, 4, "cpu", torch.float32)
p_idx = gb.config.mask_geometry_components.index("p")
p_vals = feats[..., p_idx]
check("p in [0, 1] for random probability input",
     bool((p_vals >= 0).all()) and bool((p_vals <= 1).all()),
     f"min={p_vals.min():.4f} max={p_vals.max():.4f}")

print()
print("=" * 70)
print("B: boundary uncertainty u_i in [0, 1], and matches known entropy values")
print("=" * 70)
u_idx = gb.config.mask_geometry_components.index("u")
u_vals = feats[..., u_idx]
check("u in [0, 1] for random probability input",
     bool((u_vals >= 0).all()) and bool((u_vals <= 1).all()),
     f"min={u_vals.min():.4f} max={u_vals.max():.4f}")

# P == 0.5 everywhere -> maximum entropy -> u == 1 exactly (up to the eps
# stabiliser); P == 0 or 1 everywhere -> minimum entropy -> u ~= 0.
half = torch.full((1, 1, 320, 320), 0.5)
zero = torch.zeros((1, 1, 320, 320))
one = torch.ones((1, 1, 320, 320))
avail1 = torch.ones(1)
feats_half, _ = gb._geometric_mask_features(half, avail1, None, avail1, 1, "cpu", torch.float32)
feats_zero, _ = gb._geometric_mask_features(zero, avail1, None, avail1, 1, "cpu", torch.float32)
feats_one, _ = gb._geometric_mask_features(one, avail1, None, avail1, 1, "cpu", torch.float32)
check("u ~= 1 when P == 0.5 everywhere (maximum entropy)",
     bool(torch.allclose(feats_half[..., u_idx], torch.ones_like(feats_half[..., u_idx]), atol=1e-3)),
     f"value={feats_half[0, 0, u_idx].item():.6f}")
check("u ~= 0 when P == 0 everywhere (minimum entropy)",
     bool(torch.allclose(feats_zero[..., u_idx], torch.zeros_like(feats_zero[..., u_idx]), atol=1e-3)),
     f"value={feats_zero[0, 0, u_idx].item():.6f}")
check("u ~= 0 when P == 1 everywhere (minimum entropy)",
     bool(torch.allclose(feats_one[..., u_idx], torch.zeros_like(feats_one[..., u_idx]), atol=1e-3)),
     f"value={feats_one[0, 0, u_idx].item():.6f}")
check("binary fallback (P in {0,1} only) gives u == 0 EXACTLY, not just approximately "
     "(entropy of a hard binary map is genuinely zero, not merely small)",
     float(feats_zero[0, 0, u_idx].item()) == 0.0 and float(feats_one[0, 0, u_idx].item()) == 0.0)

print()
print("=" * 70)
print("C: signed distance d_i finite, clipped to [-1, 1]")
print("=" * 70)
d_idx = gb.config.mask_geometry_components.index("d")
d_vals = feats[..., d_idx]
check("d finite (no NaN/Inf) for random probability input",
     bool(torch.isfinite(d_vals).all()))
check("d in [-1, 1] for random probability input",
     bool((d_vals >= -1.0).all()) and bool((d_vals <= 1.0).all()),
     f"min={d_vals.min():.4f} max={d_vals.max():.4f}")

print()
print("=" * 70)
print("D: sign convention -- interior > 0, exterior < 0, boundary ~ 0")
print("=" * 70)
# A square lesion in the middle third of the frame: interior/exterior/boundary
# grid nodes are known in advance from the geometry alone.
square = torch.zeros(1, 1, 300, 300)
square[:, :, 100:200, 100:200] = 1.0  # lesion occupies the middle third
feats_sq, _ = gb._geometric_mask_features(square, torch.ones(1), None, torch.ones(1), 1, "cpu", torch.float32)
d_grid = feats_sq[0, :, d_idx].view(10, 10)
check("interior node (grid centre, deep inside the lesion) has d > 0",
     float(d_grid[5, 5]) > 0, f"d={float(d_grid[5, 5]):.4f}")
check("exterior node (grid corner, far outside the lesion) has d < 0",
     float(d_grid[0, 0]) < 0, f"d={float(d_grid[0, 0]):.4f}")
# The lesion edge sits at column 100-200 of 300, i.e. grid columns ~3.3-6.7 of
# 10: column 3 (pixels 90-120) straddles the left edge, so |d| there should be
# small relative to the deep-interior/far-exterior values above.
check("boundary-straddling node has smaller |d| than the deep-interior node",
     abs(float(d_grid[5, 3])) < abs(float(d_grid[5, 5])),
     f"boundary |d|={abs(float(d_grid[5, 3])):.4f} vs interior |d|={abs(float(d_grid[5, 5])):.4f}")

print()
print("=" * 70)
print("E: missing mask (mask_available=False, mask_prob_available=False) "
     "-> exactly zero residual, i.e. new_nodes == base_nodes")
print("=" * 70)
for mode in ("prob_geom_residual", "prob_geom_quality_residual"):
    torch.manual_seed(2)
    gb2 = GraphBuilder(base_config(mask_mode=mode))
    # Perturb the encoder off zero-init so a passing check is not trivially
    # true just because encoder(anything) == 0 regardless of input.
    with torch.no_grad():
        for p in gb2.mask_residual_encoder.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    prob_missing = torch.zeros(2, 1, 320, 320)  # data_loader.py's convention for "no prob map"
    lesion_missing = torch.zeros(2, 1, 320, 320)
    avail0 = torch.zeros(2)
    mask_features_missing, avail_check = gb2._geometric_mask_features(
        prob_missing, avail0, lesion_missing, avail0, 2, "cpu", torch.float32)
    check(f"'{mode}': availability is exactly 0 for a fully-missing sample",
         bool(torch.equal(avail_check, torch.zeros(2))))
    check(f"'{mode}': geometric features are exactly zero for a fully-missing sample "
         "(not merely gated later)",
         bool(torch.equal(mask_features_missing, torch.zeros_like(mask_features_missing))))
    # End-to-end: a fully-missing sample's node state must equal the base
    # ("none") representation exactly, even with the encoder moved off zero.
    torch.manual_seed(2)
    gb2_none = GraphBuilder(base_config(mask_mode="none"))
    with torch.no_grad():
        out_missing = gb2(images, lesion_masks=lesion_missing, mask_available=avail0,
                          mask_prob=prob_missing, mask_prob_available=avail0, feature_map=fmap[:2])
        out_base_missing = gb2_none(images, lesion_masks=None, mask_available=avail0, feature_map=fmap[:2])
    check(f"'{mode}': a fully-missing sample's node state == base/none exactly, "
         "even with a perturbed (non-zero) encoder",
         bool(torch.equal(out_missing.x, out_base_missing.x)))

print()
print("=" * 70)
print("F: zero-init -- a freshly constructed encoder contributes exactly zero "
     "regardless of input, so new_nodes == base_nodes at initialisation")
print("=" * 70)
for mode in ("prob_geom_residual", "prob_geom_quality_residual"):
    torch.manual_seed(3)
    gb3 = GraphBuilder(base_config(mask_mode=mode))
    prob_real = torch.rand(2, 1, 320, 320)
    avail1b = torch.ones(2)
    with torch.no_grad():
        out = gb3(images, lesion_masks=None, mask_available=avail1b,
                 mask_prob=prob_real, mask_prob_available=avail1b,
                 mask_quality=torch.rand(2), mask_quality_missing=torch.zeros(2, dtype=torch.bool),
                 feature_map=fmap[:2])
    torch.manual_seed(3)
    gb3_none = GraphBuilder(base_config(mask_mode="none"))
    with torch.no_grad():
        out_base = gb3_none(images, lesion_masks=None, mask_available=torch.zeros(2), feature_map=fmap[:2])
    check(f"'{mode}' at init: a real, available probability map still produces exactly the "
         "base/none node state (freshly zero-initialised encoder)",
         bool(torch.equal(out.x, out_base.x)),
         f"max abs diff = {(out.x - out_base.x).abs().max().item():.3e}")
    with torch.no_grad():
        probe = gb3.mask_residual_encoder(torch.randn(5, len(gb3.config.mask_geometry_components)))
    check(f"'{mode}': mask_residual_encoder(anything) == 0 exactly at construction",
         bool(torch.equal(probe, torch.zeros_like(probe))))

print()
print("=" * 70)
print("G: quality ablation -- prob_geom_quality_residual(q=1) == prob_geom_residual; "
     "prob_geom_quality_residual(q=0) == none/base")
print("=" * 70)
torch.manual_seed(4)
gb_raw_g = GraphBuilder(base_config(mask_mode="prob_geom_residual"))
torch.manual_seed(4)
gb_q_g = GraphBuilder(base_config(mask_mode="prob_geom_quality_residual"))
torch.manual_seed(4)
gb_none_g = GraphBuilder(base_config(mask_mode="none"))
# Move both encoders off zero-init IDENTICALLY so the comparison is not
# trivially true because everything is still 0.
torch.manual_seed(99)
perturbation = [torch.randn_like(p) * 0.1 for p in gb_raw_g.mask_residual_encoder.parameters()]
with torch.no_grad():
    for p, d in zip(gb_raw_g.mask_residual_encoder.parameters(), perturbation):
        p.add_(d)
    for p, d in zip(gb_q_g.mask_residual_encoder.parameters(), perturbation):
        p.add_(d)
prob_g = torch.rand(2, 1, 320, 320)
avail_g = torch.ones(2)

def run_g(gb_, quality=None, quality_missing=None):
    with torch.no_grad():
        return gb_(images, lesion_masks=None, mask_available=avail_g,
                  mask_prob=prob_g, mask_prob_available=avail_g,
                  mask_quality=quality, mask_quality_missing=quality_missing,
                  feature_map=fmap[:2]).x

x_raw_g = run_g(gb_raw_g)
x_q1 = run_g(gb_q_g, quality=torch.ones(2), quality_missing=torch.zeros(2, dtype=torch.bool))
x_q0 = run_g(gb_q_g, quality=torch.zeros(2), quality_missing=torch.zeros(2, dtype=torch.bool))
with torch.no_grad():
    x_base = gb_none_g(images, lesion_masks=None, mask_available=torch.zeros(2), feature_map=fmap[:2]).x
check("prob_geom_quality_residual(q=1) == prob_geom_residual (same node representation)",
     bool(torch.equal(x_q1, x_raw_g)),
     f"max abs diff = {(x_q1 - x_raw_g).abs().max().item():.3e}")
check("prob_geom_quality_residual(q=0) == none/base node representation",
     bool(torch.equal(x_q0, x_base)),
     f"max abs diff = {(x_q0 - x_base).abs().max().item():.3e}")

print()
print("=" * 70)
print("H: KNN topology unchanged -- edge_index identical between none and both "
     "geometric modes when the feature map is identical")
print("=" * 70)
with torch.no_grad():
    out_none_h = gb_none_g(images, lesion_masks=None, mask_available=torch.zeros(2), feature_map=fmap[:2])
    out_raw_h = gb_raw_g(images, lesion_masks=None, mask_available=avail_g,
                        mask_prob=prob_g, mask_prob_available=avail_g, feature_map=fmap[:2])
    out_q_h = gb_q_g(images, lesion_masks=None, mask_available=avail_g,
                     mask_prob=prob_g, mask_prob_available=avail_g,
                     mask_quality=torch.rand(2), mask_quality_missing=torch.zeros(2, dtype=torch.bool),
                     feature_map=fmap[:2])
check("edge_index identical: none vs prob_geom_residual",
     bool(torch.equal(out_none_h.edge_index, out_raw_h.edge_index)))
check("edge_index identical: none vs prob_geom_quality_residual",
     bool(torch.equal(out_none_h.edge_index, out_q_h.edge_index)))
check("edge_type identical across all three",
     bool(torch.equal(out_none_h.edge_type, out_raw_h.edge_type))
     and bool(torch.equal(out_none_h.edge_type, out_q_h.edge_type)))

print()
print("=" * 70)
print("I: empty/full masks never produce NaN/Inf, end-to-end through forward()")
print("=" * 70)
for mode in ("prob_geom_residual", "prob_geom_quality_residual"):
    for name, prob_tensor in (("empty (all zero)", torch.zeros(2, 1, 320, 320)),
                              ("full (all one)", torch.ones(2, 1, 320, 320))):
        torch.manual_seed(5)
        gb4 = GraphBuilder(base_config(mask_mode=mode))
        with torch.no_grad():
            for p in gb4.mask_residual_encoder.parameters():
                p.add_(torch.randn_like(p) * 0.1)
            out = gb4(images, lesion_masks=None, mask_available=torch.ones(2),
                     mask_prob=prob_tensor, mask_prob_available=torch.ones(2),
                     mask_quality=torch.rand(2), mask_quality_missing=torch.zeros(2, dtype=torch.bool),
                     feature_map=fmap[:2])
        check(f"'{mode}' with {name} probability map: x has no NaN/Inf",
             bool(torch.isfinite(out.x).all()))

print()
print("=" * 70)
print("J: mask_geometry_components ablation switch -- p / pd / pdu all construct "
     "and run, with an encoder input width matching the selected subset")
print("=" * 70)
for components in ("p", "pd", "pdu"):
    torch.manual_seed(6)
    gb5 = GraphBuilder(base_config(mask_mode="prob_geom_residual", mask_geometry_components=components))
    check(f"components={components!r}: encoder input width == {len(components)}",
         gb5.mask_residual_encoder[0].in_features == len(components))
    with torch.no_grad():
        out = gb5(images, lesion_masks=None, mask_available=torch.ones(2),
                 mask_prob=torch.rand(2, 1, 320, 320), mask_prob_available=torch.ones(2),
                 feature_map=fmap[:2])
    check(f"components={components!r}: forward produces the expected node count",
         out.x.shape[0] == 200)

print()
print("=" * 70)
print("K: legacy modes and the coverage-residual pair are untouched by this "
     "family's existence")
print("=" * 70)
for mode in ("none", "raw", "hard_qc", "soft", "raw_residual", "soft_residual"):
    torch.manual_seed(7)
    gbk = GraphBuilder(base_config(mask_mode=mode))
    check(f"'{mode}': mask_residual_encoder input width unaffected by "
         "GEOMETRIC_RESIDUAL_MODES existing "
         "(3 for the coverage pair, None for none/raw/hard_qc/soft)",
         (gbk.mask_residual_encoder is None) if mode not in ("raw_residual", "soft_residual")
         else (gbk.mask_residual_encoder[0].in_features == 3))

print()
print("=" * 70)
print("L: node_projector input width unaffected by the geometric residual "
     "(region block stays zero, exactly like raw_residual/soft_residual)")
print("=" * 70)
torch.manual_seed(8)
gb_l_none = GraphBuilder(base_config(mask_mode="none"))
torch.manual_seed(8)
gb_l_geom = GraphBuilder(base_config(mask_mode="prob_geom_residual"))
check("node_projector Linear input width identical between none and prob_geom_residual",
     gb_l_none.node_projector[0].in_features == gb_l_geom.node_projector[0].in_features)

print()
print("=" * 70)
print("M: full pipeline -- probability maps stay continuous (bilinear, never "
     "thresholded) and CNN input remains byte-identical across every mask mode, "
     "including the two new ones")
print("=" * 70)
root = Path(tempfile.mkdtemp(prefix="prob_geom_pipeline_"))
try:
    img_dir = root / "images"
    img_dir.mkdir()
    rng = np.random.RandomState(0)
    n_samples = 2
    rows = []
    for i in range(n_samples):
        image_id = f"img{i:03d}"
        Image.fromarray(rng.randint(0, 255, (320, 320, 3), dtype=np.uint8)).save(
            img_dir / f"{image_id}.jpg", quality=95)
        mask = np.zeros((320, 320), dtype=np.uint8)
        mask[80:220, 80:220] = 255
        Image.fromarray(mask).save(img_dir / f"{image_id}_mask.png")
        # A genuinely continuous "probability map": a soft ramp, not {0, 255}.
        prob_arr = (rng.rand(320, 320) * 255).astype(np.uint8)
        Image.fromarray(prob_arr).save(img_dir / f"{image_id}_prob.png")
        rows.append({"image": image_id, "label": ["MEL", "NV"][i], "sex": "female",
                    "age_approx": 40 + i, "mask_path": f"{image_id}_mask.png",
                    "mask_prob_path": f"{image_id}_prob.png", "mask_quality": [0.9, 0.4][i]})
    df = pd.DataFrame(rows)
    csv_path = root / "train.csv"
    df.to_csv(csv_path, index=False)

    class Args:
        image_dir = str(img_dir); label_col = "label"; image_id_col = "image"
        age_col = "age_approx"; sex_col = "sex"; mask_col = "mask_path"; mask_dir = None
        mask_quality_col = "mask_quality"; img_size = 320
        mask_prob_col = "mask_prob_path"; mask_prob_dir = None

    all_modes = ("none", "raw", "hard_qc", "soft", "raw_residual", "soft_residual",
                "prob_geom_residual", "prob_geom_quality_residual")
    imply_ignore_qc = {"raw", "soft", "raw_residual", "soft_residual",
                       "prob_geom_residual", "prob_geom_quality_residual"}

    datasets = {}
    for mode in all_modes:
        Args.ignore_mask_qc = mode in imply_ignore_qc
        datasets[mode] = SkinLesionDataset(data_config(str(csv_path), Args, augment=False))

    for i in range(n_samples):
        images_by_mode = {mode: datasets[mode][i]["image"] for mode in all_modes}
        ref = images_by_mode["none"]
        all_equal = all(torch.equal(ref, t) for t in images_by_mode.values())
        check(f"sample {i}: image tensor identical across all {len(all_modes)} mask modes "
             "(including the two new prob_geom modes)", all_equal)

    # The probability map itself: loaded via prob_map_to_tensor, must stay
    # continuous (many distinct values), not collapse to {0, 1} like a mask.
    item = datasets["prob_geom_residual"][0]
    prob_tensor = item["mask_prob"]
    n_unique = torch.unique(prob_tensor).numel()
    check("loaded probability map has many distinct values, i.e. was NOT thresholded to binary",
         n_unique > 10, f"{n_unique} unique values")
    check("loaded probability map values lie in [0, 1]",
         bool((prob_tensor >= 0).all()) and bool((prob_tensor <= 1).all()))
    check("mask_prob_available is True for a row with a resolvable probability map file",
         bool(item["mask_prob_available"].item()))

    # A mode that never configured mask_prob_col at all must get an
    # all-zero, unavailable mask_prob -- the pre-existing/default behaviour.
    class ArgsNoProb(Args):
        mask_prob_col = None
    ds_no_prob = SkinLesionDataset(data_config(str(csv_path), ArgsNoProb, augment=False))
    item_no_prob = ds_no_prob[0]
    check("mask_prob_col=None (default): mask_prob_available is False and mask_prob is all-zero",
         (not bool(item_no_prob["mask_prob_available"].item()))
         and bool(torch.equal(item_no_prob["mask_prob"], torch.zeros_like(item_no_prob["mask_prob"]))))

    torch.manual_seed(0)
    models_by_mode = {}
    for mode in all_modes:
        torch.manual_seed(0)
        cfg = CNNViGHybridConfig(num_classes=2, mask_mode=mode)
        m = CNNViGHybrid(cfg, pretrained=False)
        m.eval()
        models_by_mode[mode] = m

    same_cnn = all(
        all(torch.equal(a, b) for a, b in zip(models_by_mode["none"].stem.parameters(), m.stem.parameters()))
        for m in models_by_mode.values())
    check("CNN backbone weights identical across all mask_mode model constructions, "
         "including the two new ones (seed control)", same_cnn)

    for i in range(n_samples):
        x = datasets["none"][i]["image"].unsqueeze(0)
        logits_by_mode = {}
        with torch.no_grad():
            for mode, m in models_by_mode.items():
                fmap_i = m.features(x)
                logits_by_mode[mode] = m.cnn_head(torch.flatten(m.pool(fmap_i), 1))
        ref = logits_by_mode["none"]
        all_equal = all(torch.equal(ref, t) for t in logits_by_mode.values())
        check(f"sample {i}: CNN-only logits identical across all {len(all_modes)} mask modes",
             all_equal)
finally:
    shutil.rmtree(root, ignore_errors=True)

print()
print("=" * 70)
print(f"SUMMARY: {len(PASS)} passed, {len(FAIL)} failed")
print("=" * 70)
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
