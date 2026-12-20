"""Regression test for train_cnn_vig_hybrid.py's vig_warmup -> joint phase
transition, specifically the --freeze-layer4 control.

Bug this guards against: apply_phase()/build_joint_optimizer_and_scheduler()
correctly freezing layer4 during vig_warmup regardless of freeze_layer4 (both
cases look identical there), but silently re-enabling it at the joint
transition because freeze_layer4 wasn't actually threaded through to that
call site -- warmup logs look fine, and the bug is only visible in the joint
phase's [joint] trainable ... layer4:<nonzero> line.

Covers both freeze_layer4=False (ordinary recipe, must be unchanged) and
freeze_layer4=True (frozen-backbone control), across both phases, plus
optimizer-group membership -- and includes two deliberately-broken negative
cases to prove assert_phase_invariants/assert_joint_optimizer_invariants
actually catch this failure mode rather than passing vacuously.

CPU-only, ~seconds; builds one untrained ResNet-50 (pretrained=False, no
download). No cluster/GPU/real data needed.

    python scripts/test_freeze_layer4_phases.py
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.cnn_vig_hybrid import CNNViGHybrid, CNNViGHybridConfig  # noqa: E402
from train_cnn_vig_hybrid import (  # noqa: E402
    apply_phase, assert_phase_invariants, assert_joint_optimizer_invariants,
    build_joint_optimizer_and_scheduler,
)

PASS, FAIL = [], []


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASS if condition else FAIL).append(name)
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def raises(fn, exc_type=AssertionError) -> bool:
    try:
        fn()
    except exc_type:
        return True
    except Exception as e:  # wrong exception type -- still a failure to report accurately
        print(f"    (raised {type(e).__name__} instead of {exc_type.__name__}: {e})")
        return False
    return False


def fake_args(freeze_layer4: bool) -> types.SimpleNamespace:
    return types.SimpleNamespace(freeze_layer4=freeze_layer4, epochs=10,
                                 vig_warmup_epochs=4, joint_warmup_epochs=3)


def group_params(optimizer, name):
    by_name = {g["name"]: g for g in optimizer.param_groups}
    return by_name.get(name, {"params": []})["params"]


print("=" * 70)
print("Building one small CPU-only model (pretrained=False, shared across both cases)")
print("=" * 70)
model = CNNViGHybrid(CNNViGHybridConfig(num_classes=4, mask_mode="none"), pretrained=False)
model.eval()

for freeze_layer4 in (False, True):
    print()
    print("=" * 70)
    print(f"freeze_layer4={freeze_layer4}")
    print("=" * 70)

    # --- vig_warmup: must be identical regardless of freeze_layer4 ---------
    apply_phase(model, "vig_warmup", freeze_layer4=freeze_layer4)
    check("vig_warmup: assert_phase_invariants passes",
         not raises(lambda: assert_phase_invariants(model, "vig_warmup", freeze_layer4)))
    check("vig_warmup: layer4 frozen",
         not any(p.requires_grad for p in model.layer4.parameters()))
    check("vig_warmup: graph_builder trainable",
         any(p.requires_grad for p in model.graph_builder.parameters()))
    check("vig_warmup: vig trainable",
         any(p.requires_grad for p in model.vig.parameters()))
    check("vig_warmup: fusion_logit frozen (alpha fixed at init)",
         not model.fusion_logit.requires_grad)

    # --- joint --------------------------------------------------------------
    apply_phase(model, "joint", freeze_layer4=freeze_layer4)
    check("joint: assert_phase_invariants passes",
         not raises(lambda: assert_phase_invariants(model, "joint", freeze_layer4)))
    layer4_trainable = any(p.requires_grad for p in model.layer4.parameters())
    if freeze_layer4:
        check("joint (frozen control): layer4 stays frozen", not layer4_trainable)
    else:
        check("joint (ordinary recipe): layer4 becomes trainable", layer4_trainable)
    check("joint: graph_builder still trainable",
         any(p.requires_grad for p in model.graph_builder.parameters()))
    check("joint: vig still trainable",
         any(p.requires_grad for p in model.vig.parameters()))
    check("joint: fusion_logit (alpha) trainable in both recipes",
         model.fusion_logit.requires_grad)

    # --- joint optimizer group membership -----------------------------------
    optimizer, _ = build_joint_optimizer_and_scheduler(model, fake_args(freeze_layer4))
    check("joint optimizer: assert_joint_optimizer_invariants passes",
         not raises(lambda: assert_joint_optimizer_invariants(optimizer, freeze_layer4)))
    layer4_group = group_params(optimizer, "layer4")
    if freeze_layer4:
        check("joint optimizer: no (non-empty) layer4 group when frozen", len(layer4_group) == 0)
    else:
        check("joint optimizer: layer4 group present and non-empty", len(layer4_group) > 0)
    check("joint optimizer: vig group present and non-empty", len(group_params(optimizer, "vig")) > 0)
    check("joint optimizer: fusion_gate group present and non-empty",
         len(group_params(optimizer, "fusion_gate")) > 0)
    ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    check("joint optimizer: no parameter appears in more than one group",
         len(ids) == len(set(ids)))

print()
print("=" * 70)
print("Negative controls: the guards must actually fire on the reported bug,")
print("not just happen to pass on correct code")
print("=" * 70)

apply_phase(model, "joint", freeze_layer4=True)
for p in model.layer4.parameters():
    p.requires_grad_(True)          # reproduce the reported bug by hand
check("assert_phase_invariants raises when layer4 is wrongly re-enabled under freeze_layer4=True",
     raises(lambda: assert_phase_invariants(model, "joint", True)))
apply_phase(model, "joint", freeze_layer4=True)  # restore correct state for any later use

apply_phase(model, "joint", freeze_layer4=False)
model.fusion_logit.requires_grad_(False)
check("assert_phase_invariants raises when fusion_logit is wrongly left frozen in joint",
     raises(lambda: assert_phase_invariants(model, "joint", False)))
apply_phase(model, "joint", freeze_layer4=False)

optimizer, _ = build_joint_optimizer_and_scheduler(model, fake_args(True))
optimizer.param_groups.append(
    {"params": list(model.layer4.parameters()), "lr": 1e-6, "name": "layer4"})
check("assert_joint_optimizer_invariants raises on a stray non-empty layer4 group "
     "when freeze_layer4=True",
     raises(lambda: assert_joint_optimizer_invariants(optimizer, True)))

print()
print("=" * 70)
print(f"SUMMARY: {len(PASS)} passed, {len(FAIL)} failed")
print("=" * 70)
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
