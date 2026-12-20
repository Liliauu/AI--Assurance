"""Verification suite for graph_builder.py's mask_mode="raw_residual" /
"soft_residual" (corrected split, mask_residual_version=2): legacy modes
(none/raw/hard_qc/soft) unchanged [A-D], both residual modes load the same
raw masks [E-F], raw_residual is invariant to mask_quality [G], soft_residual
reduces to raw_residual at q=1 and to the base/none representation at q=0,
and scales linearly in between [H-J], missing masks zero out both [K], the
mask never also enters the legacy concatenated region block [L], and KNN
topology is untouched [M]. No cluster/GPU/real images needed -- synthetic
tensors only.

    python scripts/test_raw_residual_mask_mode.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from graph_builder import GraphBuildConfig, GraphBuilder  # noqa: E402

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


def synthetic_inputs(batch=2):
    torch.manual_seed(0)
    fmap = torch.randn(batch, 2048, 10, 10)
    mask = torch.zeros(batch, 1, 320, 320)
    mask[:, :, 80:240, 80:240] = 1.0
    mask_available = torch.tensor([1.0, 1.0])
    mask_quality = torch.tensor([0.9, 0.6])
    mask_quality_missing = torch.tensor([False, False])
    images = torch.zeros(batch, 3, 320, 320)  # unused in grid mode
    return images, fmap, mask, mask_available, mask_quality, mask_quality_missing


print("=" * 70)
print("A-D: legacy modes unchanged")
print("=" * 70)
images, fmap, mask, mask_available, mask_quality, mask_quality_missing = synthetic_inputs()

for mode in ("none", "raw", "hard_qc", "soft"):
    torch.manual_seed(1)
    gb = GraphBuilder(base_config(mask_mode=mode))
    check(f"'{mode}': no mask_residual_encoder/mask_fusion_logit constructed",
         gb.mask_residual_encoder is None and gb.mask_fusion_logit is None)
    out = gb(images, lesion_masks=mask, mask_available=mask_available,
            mask_quality=mask_quality, feature_map=fmap)
    check(f"'{mode}': forward still produces a Batch with the expected node count",
         out.x.shape[0] == 2 * 100 and out.x.shape[1] == 64)
    regions = gb._region_features(mask, mask_available, mask_quality, 2, "cpu", torch.float32)
    if mode == "none":
        check(f"'{mode}': region block is exactly zero", bool(torch.equal(regions, torch.zeros_like(regions))))
    else:
        check(f"'{mode}': region block is NOT all-zero (mask actually consulted)",
             not bool(torch.equal(regions, torch.zeros_like(regions))))

print()
print("=" * 70)
print("E-F: both residual modes load the same raw masks, forward/backward works")
print("=" * 70)
for mode in ("raw_residual", "soft_residual"):
    torch.manual_seed(2)
    gb_rr = GraphBuilder(base_config(mask_mode=mode))
    check(f"'{mode}': mask_residual_version stored", gb_rr.config.mask_residual_version == 2)
    out_rr = gb_rr(images, lesion_masks=mask, mask_available=mask_available,
                  mask_quality=mask_quality, mask_quality_missing=mask_quality_missing, feature_map=fmap)
    out_rr.x.pow(2).sum().backward()
    check(f"'{mode}': forward produced a Batch and backward completed", out_rr.x.shape[0] == 200)
    mf, avail = gb_rr._continuous_mask_features(mask, mask_available, 2, "cpu", torch.float32)
    check(f"'{mode}': continuous mask_features computed from the actual mask "
         "(non-zero, no hard thresholds/core_threshold/surrounding_threshold involved)",
         bool((mf.abs().sum() > 0).item()) and bool((avail > 0).all().item()))

print()
print("=" * 70)
print("L: mask residual does not enter the legacy concatenated region block")
print("=" * 70)
for mode in ("raw_residual", "soft_residual"):
    torch.manual_seed(2)
    gb = GraphBuilder(base_config(mask_mode=mode))
    regions = gb._region_features(mask, mask_available, mask_quality, 2, "cpu", torch.float32)
    check(f"'{mode}': _region_features returns exactly zero (treated identically to 'none')",
         bool(torch.equal(regions, torch.zeros_like(regions))))

print()
print("=" * 70)
print("Shared setup for G-K, M: two builders with identical node_projector weights")
print("=" * 70)
torch.manual_seed(3)
gb_none = GraphBuilder(base_config(mask_mode="none"))
torch.manual_seed(3)
gb_raw = GraphBuilder(base_config(mask_mode="raw_residual"))
torch.manual_seed(3)
gb_soft = GraphBuilder(base_config(mask_mode="soft_residual"))
same_proj_raw = all(torch.equal(a, b) for a, b in
                    zip(gb_none.node_projector.parameters(), gb_raw.node_projector.parameters()))
same_proj_soft = all(torch.equal(a, b) for a, b in
                     zip(gb_none.node_projector.parameters(), gb_soft.node_projector.parameters()))
same_enc = all(torch.equal(a, b) for a, b in
              zip(gb_raw.mask_residual_encoder.parameters(), gb_soft.mask_residual_encoder.parameters()))
check("node_projector identical across none/raw_residual/soft_residual (seed control)",
     same_proj_raw and same_proj_soft)
check("mask_residual_encoder identical between raw_residual and soft_residual (same architecture+init)",
     same_enc)
# Perturb the shared encoder off zero-init identically on both, so G/H/I/J are
# not trivially true just because the encoder still outputs 0 for everything.
torch.manual_seed(99)
perturbation = [torch.randn_like(p) * 0.1 for p in gb_raw.mask_residual_encoder.parameters()]
with torch.no_grad():
    for p, d in zip(gb_raw.mask_residual_encoder.parameters(), perturbation):
        p.add_(d)
    for p, d in zip(gb_soft.mask_residual_encoder.parameters(), perturbation):
        p.add_(d)
same_enc_after = all(torch.equal(a, b) for a, b in
                    zip(gb_raw.mask_residual_encoder.parameters(), gb_soft.mask_residual_encoder.parameters()))
check("mask_residual_encoder still identical after an off-zero-init perturbation "
     "(so later checks aren't trivially true because everything is still 0)", same_enc_after)


def run(gb, quality=None, quality_missing=None, avail=None):
    with torch.no_grad():
        return gb(images, lesion_masks=mask, mask_available=(avail if avail is not None else mask_available),
                 mask_quality=quality, mask_quality_missing=quality_missing, feature_map=fmap).x


x_none = run(gb_none)
x_raw = run(gb_raw)

print()
print("=" * 70)
print("G: raw_residual is invariant to mask_quality")
print("=" * 70)
x_raw_q0 = run(gb_raw, quality=torch.tensor([0.0, 0.0]))
x_raw_q1 = run(gb_raw, quality=torch.tensor([1.0, 1.0]))
check("raw_residual node representation identical for mask_quality=0.0 vs 1.0",
     bool(torch.equal(x_raw_q0, x_raw_q1)),
     f"max abs diff = {(x_raw_q0 - x_raw_q1).abs().max().item():.3e}")
check("... and also identical to the no-quality-argument call above",
     bool(torch.equal(x_raw, x_raw_q1)))

print()
print("=" * 70)
print("H: soft_residual(q=1) == raw_residual, at the node representation")
print("=" * 70)
x_soft_q1 = run(gb_soft, quality=torch.tensor([1.0, 1.0]), quality_missing=torch.tensor([False, False]))
check("soft_residual(q=1) exactly equals raw_residual's node representation",
     bool(torch.equal(x_soft_q1, x_raw)),
     f"max abs diff = {(x_soft_q1 - x_raw).abs().max().item():.3e}")

print()
print("=" * 70)
print("I: soft_residual(q=0) == base/none node representation")
print("=" * 70)
x_soft_q0 = run(gb_soft, quality=torch.tensor([0.0, 0.0]), quality_missing=torch.tensor([False, False]))
check("soft_residual(q=0) exactly equals none's node representation, EVEN THOUGH a real mask loaded",
     bool(torch.equal(x_soft_q0, x_none)),
     f"max abs diff = {(x_soft_q0 - x_none).abs().max().item():.3e}")

print()
print("=" * 70)
print("J: intermediate q -- delta_soft(q) == q * delta_raw, before ViG")
print("=" * 70)
delta_raw = x_raw - x_none
for q_val in (0.25, 0.50, 0.75):
    x_soft_q = run(gb_soft, quality=torch.tensor([q_val, q_val]), quality_missing=torch.tensor([False, False]))
    delta_soft = x_soft_q - x_none
    expected = q_val * delta_raw
    check(f"q={q_val}: delta_soft == q * delta_raw",
         bool(torch.allclose(delta_soft, expected, atol=1e-5)),
         f"max abs diff = {(delta_soft - expected).abs().max().item():.3e}")

print()
print("=" * 70)
print("K: missing mask (mask_available=False) -> exactly zero residual in both modes")
print("=" * 70)
avail_missing = torch.tensor([1.0, 0.0])  # sample 1 has no mask
x_none_missing = run(gb_none, avail=avail_missing)
x_raw_missing = run(gb_raw, quality=mask_quality, avail=avail_missing)
x_soft_missing = run(gb_soft, quality=torch.tensor([0.9, 0.9]), quality_missing=torch.tensor([False, False]),
                     avail=avail_missing)
sample1 = slice(100, 200)
check("raw_residual: sample with no mask exactly equals none's representation",
     bool(torch.equal(x_raw_missing[sample1], x_none_missing[sample1])))
check("soft_residual: sample with no mask exactly equals none's representation "
     "(even with mask_quality=0.9, i.e. availability -- not quality -- gates this)",
     bool(torch.equal(x_soft_missing[sample1], x_none_missing[sample1])))

print()
print("=" * 70)
print("K (continued): soft_residual -- missing/unparseable QUALITY (not availability) "
     "forces q=0, never silently 1")
print("=" * 70)
x_soft_qmissing = run(gb_soft, quality=torch.tensor([1.0, 1.0]), quality_missing=torch.tensor([True, True]))
check("soft_residual with mask_quality_missing=True behaves as q=0 (equals none), "
     "despite mask_quality itself saying 1.0",
     bool(torch.equal(x_soft_qmissing, x_none)),
     f"max abs diff = {(x_soft_qmissing - x_none).abs().max().item():.3e}")

print()
print("=" * 70)
print("M: KNN edge_index identical among none/raw_residual/soft_residual")
print("=" * 70)
with torch.no_grad():
    out_none = gb_none(images, lesion_masks=mask, mask_available=mask_available,
                       mask_quality=mask_quality, feature_map=fmap)
    out_raw = gb_raw(images, lesion_masks=mask, mask_available=mask_available,
                     mask_quality=mask_quality, mask_quality_missing=mask_quality_missing, feature_map=fmap)
    out_soft = gb_soft(images, lesion_masks=mask, mask_available=mask_available,
                       mask_quality=mask_quality, mask_quality_missing=mask_quality_missing, feature_map=fmap)
check("edge_index identical: none vs raw_residual", bool(torch.equal(out_none.edge_index, out_raw.edge_index)))
check("edge_index identical: none vs soft_residual", bool(torch.equal(out_none.edge_index, out_soft.edge_index)))
check("edge_type identical across all three",
     bool(torch.equal(out_none.edge_type, out_raw.edge_type))
     and bool(torch.equal(out_none.edge_type, out_soft.edge_type)))
check("knn_feature_source='visual' confirmed on all three configs",
     gb_none.config.knn_feature_source == "visual" and gb_raw.config.knn_feature_source == "visual"
     and gb_soft.config.knn_feature_source == "visual")

print()
print("=" * 70)
print("Gradient bootstrapping (both modes): beta/encoder gradient timing")
print("=" * 70)
for mode in ("raw_residual", "soft_residual"):
    torch.manual_seed(4)
    gb = GraphBuilder(base_config(mask_mode=mode))
    kwargs = dict(quality=mask_quality, quality_missing=mask_quality_missing) if mode == "soft_residual" else {}
    out1 = gb(images, lesion_masks=mask, mask_available=mask_available,
             mask_quality=kwargs.get("quality"), mask_quality_missing=kwargs.get("quality_missing"),
             feature_map=fmap)
    out1.x.pow(2).sum().backward()
    beta_grad1 = gb.mask_fusion_logit.grad
    check(f"'{mode}' step 1 (exact zero-init): beta grad is exactly 0 -- expected, not a bug "
         "(see mask_fusion_logit_init docstring)",
         beta_grad1 is not None and float(beta_grad1.abs().item()) == 0.0)
    final = gb.mask_residual_encoder[-1]
    check(f"'{mode}' step 1: encoder's FINAL layer receives non-zero gradient",
         float(final.weight.grad.abs().sum() + final.bias.grad.abs().sum()) > 0)
    opt = torch.optim.SGD(gb.parameters(), lr=0.1)
    opt.step(); opt.zero_grad()
    out2 = gb(images, lesion_masks=mask, mask_available=mask_available,
             mask_quality=kwargs.get("quality"), mask_quality_missing=kwargs.get("quality_missing"),
             feature_map=fmap)
    out2.x.pow(2).sum().backward()
    check(f"'{mode}' step 2 (after the encoder moved): beta grad is now non-zero",
         float(gb.mask_fusion_logit.grad.abs().item()) > 0)

print()
print("=" * 70)
print(f"SUMMARY: {len(PASS)} passed, {len(FAIL)} failed")
print("=" * 70)
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
