"""Regression tests for the secondary 7-class (AK+SCC -> AKIEC) evaluation
and best_7class.pt checkpoint tracking added to train_cnn_vig_hybrid.py.
Pure-function tests need no files; the end-to-end section needs a real
subprocess run on synthetic data (mask_mode="none" -- this feature is
orthogonal to the ROI-dual-view work, so it's tested independently of it).

    python scripts/test_seven_class_eval.py

Covers:
  A. build_merged_label_mapping correctness: AK and SCC land on the SAME
     merged index (AKIEC); every other class keeps its own, alphabetically
     ordered, merged index.
  B. The merge actually changes metrics the way it should: a synthetic
     AK<->SCC confusion that is WRONG in the native 8-class space becomes
     CORRECT once merged, verified against a hand-computed expected value
     -- not just "the numbers differ".
  C. merge_predicted_probabilities computes the merged-space prediction by
     summing softmax probability mass into the merged class BEFORE argmax,
     NOT by relabelling the native argmax winner -- the two disagree exactly
     when the native winner is a third class but the merged classes'
     combined mass beats it (a real bug found in review: Test B above uses
     already-hard predictions, where the two methods happen to coincide, so
     it alone could not have caught this).
  D. End-to-end: a real (synthetic-data) training run with AK/BCC/MEL/SCC
     classes produces val_*_7class columns in history.csv and a
     best_7class.pt checkpoint with correct provenance (merged_label_to_
     index, selection_metric), independent of and without disturbing
     best.pt's own (native) selection.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import resnet50

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluate_uq import classification_metrics, merge_predicted_probabilities  # noqa: E402
from train_cnn_vig_hybrid import SEVEN_CLASS_MERGE_MAP, build_merged_label_mapping  # noqa: E402

PASS, FAIL = [], []


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASS if condition else FAIL).append(name)
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


# ---------------------------------------------------------------------------
# A: build_merged_label_mapping correctness
# ---------------------------------------------------------------------------
print("=" * 70)
print("A: build_merged_label_mapping -- AK and SCC collapse onto the same AKIEC index")
print("=" * 70)

label_to_index = {"AK": 0, "BCC": 1, "BKL": 2, "DF": 3, "MEL": 4, "NV": 5, "SCC": 6, "VASC": 7}
remap, merged = build_merged_label_mapping(label_to_index, SEVEN_CLASS_MERGE_MAP)

check("7 merged classes from 8 native ones", len(merged) == 7)
check("AKIEC is one of the merged classes", "AKIEC" in merged)
check("no native class name (AK/SCC) survives into the merged space",
     "AK" not in merged and "SCC" not in merged)
check("AK and SCC map to the SAME merged index",
     int(remap[label_to_index["AK"]]) == int(remap[label_to_index["SCC"]]))
check("AK/SCC's merged index is AKIEC's index",
     int(remap[label_to_index["AK"]]) == merged["AKIEC"])
for name in ("BCC", "BKL", "DF", "MEL", "NV", "VASC"):
    check(f"{name} keeps its own distinct merged index",
         int(remap[label_to_index[name]]) == merged[name])
check("merged space is alphabetically ordered (same convention as the native space)",
     list(merged.keys()) == sorted(merged.keys()))

# Graceful degradation: a split with no AK/SCC at all.
label_to_index_no_akscc = {"BCC": 0, "MEL": 1, "NV": 2}
remap2, merged2 = build_merged_label_mapping(label_to_index_no_akscc, SEVEN_CLASS_MERGE_MAP)
check("a split with neither AK nor SCC present merges to itself (3 classes stay 3)",
     len(merged2) == 3 and set(merged2) == {"BCC", "MEL", "NV"})


# ---------------------------------------------------------------------------
# B: the merge changes metrics the way it should (hand-computed expectation)
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("B: an AK<->SCC confusion is wrong natively but correct once merged")
print("=" * 70)

# y_true: AK, AK, SCC, SCC, MEL, MEL
# y_pred: SCC, AK, AK, SCC, MEL, NV
# Native: only rows 1, 3, 4 correct (3/6 = 0.5). Merged (AK+SCC->AKIEC):
# rows 0-3 all become correct (AK/SCC confusion no longer matters), row 4
# still correct, row 5 still wrong (MEL predicted as NV -- not affected by
# this merge) -> 5/6 correct.
idx = label_to_index
y_true = np.array([idx["AK"], idx["AK"], idx["SCC"], idx["SCC"], idx["MEL"], idx["MEL"]])
y_pred = np.array([idx["SCC"], idx["AK"], idx["AK"], idx["SCC"], idx["MEL"], idx["NV"]])

native = classification_metrics(y_true, y_pred, labels=list(range(8)))
check("sanity: native accuracy is 3/6 = 0.5 (the AK<->SCC confusion counts as wrong)",
     abs(native["accuracy"] - 0.5) < 1e-9)

y_true_merged = remap[y_true]
y_pred_merged = remap[y_pred]
merged_labels = list(range(len(merged)))
merged_metrics = classification_metrics(y_true_merged, y_pred_merged, labels=merged_labels)
check("merged accuracy is 5/6 (AK<->SCC confusion now counts as correct)",
     abs(merged_metrics["accuracy"] - 5 / 6) < 1e-9)
check("merged accuracy > native accuracy for this exact confusion pattern",
     merged_metrics["accuracy"] > native["accuracy"])
check("the MEL->NV error is untouched by the merge (still wrong in both spaces)",
     bool(y_true[5] != y_pred[5]) and bool(y_true_merged[5] != y_pred_merged[5]))


# ---------------------------------------------------------------------------
# C: merge_predicted_probabilities -- probability-sum-then-argmax is NOT the
# same as native-argmax-then-relabel (a real bug caught in review: Test B
# above uses already-hard predictions, where the two methods happen to
# coincide, so it could not have caught this)
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("C: merge_predicted_probabilities computes the merged winner correctly "
     "(sum-then-argmax, not argmax-then-relabel)")
print("=" * 70)

# Exact worked example: P(AK)=0.30, P(SCC)=0.25, P(BCC)=0.35, remainder 0.10
# spread over the other 5 classes. Native argmax winner is BCC (0.35 is the
# single largest value) -- relabelling BCC gives BCC in the merged space too.
# But P(AKIEC) = P(AK)+P(SCC) = 0.55 > P(BCC) = 0.35, so the CORRECT merged
# prediction is AKIEC.
n_native = len(idx)
row = np.zeros(n_native)
remaining = [i for i in range(n_native) if i not in (idx["AK"], idx["SCC"], idx["BCC"])]
row[idx["AK"]] = 0.30
row[idx["SCC"]] = 0.25
row[idx["BCC"]] = 0.35
for i in remaining:
    row[i] = 0.10 / len(remaining)
probs_example = row[None, :]  # shape (1, n_native)

check("sanity: this probability row sums to 1", abs(probs_example.sum() - 1.0) < 1e-9)
check("sanity: the native argmax winner is BCC, not AK or SCC",
     int(probs_example.argmax(-1)[0]) == idx["BCC"])

correct_merged_pred = merge_predicted_probabilities(probs_example, remap, len(merged))
check("merge_predicted_probabilities picks AKIEC (0.30+0.25=0.55 > BCC's 0.35), "
     "NOT BCC",
     int(correct_merged_pred[0]) == merged["AKIEC"])

wrong_relabel_pred = remap[probs_example.argmax(-1)]
check("the WRONG method (argmax-then-relabel) picks BCC here -- confirms this example "
     "actually distinguishes the two methods, not a coincidence",
     int(wrong_relabel_pred[0]) == merged["BCC"])
check("the two methods DO disagree on this example (this is the exact bug being fixed)",
     int(correct_merged_pred[0]) != int(wrong_relabel_pred[0]))

# Direction of the bias: whenever the native winner already belongs to the
# target merged class, adding another non-negative probability to it cannot
# make it lose -- so the two methods must agree in that case (no bias when
# AK or SCC already wins outright).
row2 = np.zeros(n_native)
row2[idx["AK"]] = 0.50
row2[idx["SCC"]] = 0.05
row2[idx["BCC"]] = 0.20
for i in remaining:
    row2[i] = 0.25 / len(remaining)
probs_example2 = row2[None, :]
check("sanity: this second row's native argmax winner IS AK",
     int(probs_example2.argmax(-1)[0]) == idx["AK"])
agree_pred = merge_predicted_probabilities(probs_example2, remap, len(merged))
agree_relabel = remap[probs_example2.argmax(-1)]
check("when AK already wins natively, both methods agree (AKIEC either way) -- "
     "confirms the bias is one-directional, not a coin flip",
     int(agree_pred[0]) == int(agree_relabel[0]) == merged["AKIEC"])


# ---------------------------------------------------------------------------
# D: end-to-end -- real training script produces 7-class columns + best_7class.pt
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("D: end-to-end training run (mask_mode=none) with AK/BCC/MEL/SCC classes")
print("=" * 70)

root = Path(tempfile.mkdtemp(prefix="seven_class_eval_"))
try:
    img_dir = root / "images"; img_dir.mkdir()
    rng = np.random.RandomState(0)
    labels4 = ["AK", "BCC", "MEL", "SCC"]

    def make_rows(prefix: str, n_per_class: int) -> pd.DataFrame:
        rows = []
        for label in labels4:
            for i in range(n_per_class):
                image_id = f"{prefix}_{label}_{i:02d}"
                Image.fromarray(rng.randint(0, 255, (320, 320, 3), dtype=np.uint8)).save(
                    img_dir / f"{image_id}.jpg", quality=90)
                rows.append({"image": image_id, "label": label,
                            "sex": "female" if i % 2 else "male", "age_approx": 30 + i})
        return pd.DataFrame(rows)

    train_df = make_rows("train", 4)
    val_df = make_rows("val", 2)
    train_csv, val_csv = root / "train.csv", root / "val.csv"
    train_df.to_csv(train_csv, index=False); val_df.to_csv(val_csv, index=False)

    label_to_index4 = {name: i for i, name in enumerate(sorted(labels4))}  # AK,BCC,MEL,SCC

    class ResNet50Classifier(nn.Module):
        def __init__(self, num_classes, dropout=0.30):
            super().__init__()
            net = resnet50(weights=None)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
            self.layer1, self.layer2 = net.layer1, net.layer2
            self.layer3, self.layer4 = net.layer3, net.layer4
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2048, num_classes))

    torch.manual_seed(0)
    cnn = ResNet50Classifier(num_classes=len(labels4))
    ckpt_path = root / "cnn_init.pt"
    torch.save({"epoch": 0, "model": cnn.state_dict(),
               "config": {"model": "resnet50", "img_size": 320},
               "label_to_index": label_to_index4, "val_macro_f1": 0.0}, ckpt_path)

    out_root = root / "outputs"
    cmd = [
        sys.executable, str(Path(__file__).resolve().parent.parent / "train_cnn_vig_hybrid.py"),
        "--metadata-csv", str(train_csv), "--val-csv", str(val_csv),
        "--image-dir", str(img_dir), "--init-from", str(ckpt_path),
        "--image-id-col", "image", "--label-col", "label",
        "--age-col", "age_approx", "--sex-col", "sex",
        "--mask-mode", "none",
        "--output-root", str(out_root), "--run-name", "seven_class_smoke",
        "--img-size", "320", "--batch-size", "2", "--num-workers", "0",
        "--epochs", "2", "--vig-warmup-epochs", "1",
        "--early-stop-from-epoch", "10", "--early-stop-patience", "10",
        "--freeze-layer4", "--no-amp", "--seed", "42",
    ]
    proc = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent.parent),
                          capture_output=True, text=True, timeout=300)
    check("D: training script exits 0", proc.returncode == 0,
         detail="" if proc.returncode == 0 else proc.stderr[-2000:])
    check("D: startup prints the 7-class merge summary",
         "7-class merge (AK+SCC -> AKIEC)" in proc.stdout)
    check("D: AKIEC actually appears in the printed merged-class list "
         "(AK and SCC are both present in this synthetic split)",
         "AKIEC=" in proc.stdout)

    if proc.returncode == 0:
        hist_path = out_root / "seven_class_smoke" / "history.csv"
        check("D: history.csv exists", hist_path.exists())
        if hist_path.exists():
            hist = pd.read_csv(hist_path)
            needed = ["val_fused_macro_f1_7class", "val_cnn_macro_f1_7class",
                     "val_vig_macro_f1_7class", "val_accuracy_7class",
                     "val_balanced_accuracy_7class"]
            check("D: all 7-class columns present in history.csv",
                 all(c in hist.columns for c in needed))
            if all(c in hist.columns for c in needed):
                vals = hist[needed].to_numpy(dtype=float)
                check("D: every 7-class value is finite and in [0, 1]",
                     bool(np.isfinite(vals).all() and (vals >= 0).all() and (vals <= 1).all()))

        best7_path = out_root / "seven_class_smoke" / "best_7class.pt"
        check("D: best_7class.pt was written", best7_path.exists())
        if best7_path.exists():
            ck7 = torch.load(best7_path, map_location="cpu", weights_only=False)
            check("D: best_7class.pt's selection_metric is val_fused_macro_f1_7class",
                 ck7.get("selection_metric") == "val_fused_macro_f1_7class")
            check("D: best_7class.pt carries merged_label_to_index with AKIEC in it",
                 "AKIEC" in ck7.get("merged_label_to_index", {}))
            check("D: best_7class.pt's native label_to_index is untouched (still 4 native classes)",
                 len(ck7.get("label_to_index", {})) == 4)

        best_path = out_root / "seven_class_smoke" / "best.pt"
        check("D: the native best.pt was ALSO written (7-class tracking is additive, not a replacement)",
             best_path.exists())
        if best_path.exists():
            ck = torch.load(best_path, map_location="cpu", weights_only=False)
            check("D: best.pt's selection_metric is still the native val_fused_macro_f1",
                 ck.get("selection_metric") == "val_fused_macro_f1")
finally:
    shutil.rmtree(root, ignore_errors=True)


print()
print("=" * 70)
print(f"SUMMARY: {len(PASS)} passed, {len(FAIL)} failed")
print("=" * 70)
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
