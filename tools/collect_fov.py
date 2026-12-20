"""
Collect the post-field-of-view-correction training runs into the tables
Chapter 4 needs.

Reads outputs/checkpoints/fov_<recipe>_<mask_mode>_seed<seed>/test_results.json,
which train_prune.py writes at the end of a run. Reports completion status
first, because a partially finished grid silently produces a plausible-looking
but wrong mean, then the per-seed values, then the aggregate.

Only the metrics train_prune.py itself computes appear here: accuracy,
balanced accuracy, macro-F1 and the Eopp family. Macro AUROC, sensitivity,
specificity, PQD and per-group recall come from evaluate_checkpoints.py, which
re-runs the saved checkpoint; this script prints the command for it.

Usage:
    python collect_fov.py                     # grid7, all four mask modes
    python collect_fov.py --recipe grid7_ng   # the non-relational control
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.getcwd())
import argparse
import json
import re
from pathlib import Path

import pandas as pd

MODES = ["none", "raw", "hard_qc", "soft"]
SEEDS = [42, 123, 2024]
PERF = ["accuracy", "balanced_accuracy", "macro_f1"]
ATTRS = ["skin_tone", "age_group", "sex"]
FAIR = ["EOpp", "EOdd", "PQD", "worst_group_acc"]


def load(root: Path, recipe: str) -> pd.DataFrame:
    rows = []
    for run_dir in sorted(root.glob(f"fov_{recipe}_*_seed*")):
        m = re.match(rf"fov_{re.escape(recipe)}_(none|hard_qc|raw|soft)_seed(\d+)$", run_dir.name)
        if not m:
            continue
        results = run_dir / "test_results.json"
        if not results.exists():
            continue
        d = json.loads(results.read_text())
        row = {"mask_mode": m.group(1), "seed": int(m.group(2)),
               "epoch": d.get("evaluated_checkpoint_epoch")}
        row.update({k: d.get(k) for k in PERF})
        for a in ATTRS:
            row.update({f"{a}_{f}": d.get(f"{a}_{f}") for f in FAIR})
        rows.append(row)
    return pd.DataFrame(rows)


def load_cnn(root: Path) -> pd.DataFrame:
    """Row 1 of the table lives under a different name, since it has no mask mode."""
    rows = []
    for run_dir in sorted(root.glob("fov_cnn_*_seed*")):
        m = re.match(r"fov_cnn_(frozen|finetune)_seed(\d+)$", run_dir.name)
        if not m:
            continue
        results = run_dir / "test_results.json"
        if not results.exists():
            continue
        d = json.loads(results.read_text())
        row = {"mask_mode": f"cnn_{m.group(1)}", "seed": int(m.group(2)),
               "epoch": d.get("evaluated_checkpoint_epoch")}
        row.update({k: d.get(k) for k in PERF})
        for a in ATTRS:
            row.update({f"{a}_{f}": d.get(f"{a}_{f}") for f in FAIR})
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", default="grid7")
    ap.add_argument("--checkpoint-root", default="outputs/checkpoints")
    ap.add_argument("--modes", nargs="*", default=None)
    ap.add_argument("--with-cnn", action="store_true",
                    help="also list the CNN baseline runs (fov_cnn_<variant>_seed<seed>)")
    args = ap.parse_args()
    modes = args.modes or MODES

    root = Path(args.checkpoint_root)
    frame = load(root, args.recipe)
    if args.with_cnn:
        cnn = load_cnn(root)
        if not cnn.empty:
            print("=" * 74)
            print("CNN BASELINE (table row 1) -- per seed")
            print("=" * 74)
            cols = ["mask_mode", "seed", "epoch"] + PERF + [f"skin_tone_{f}" for f in FAIR]
            print(cnn[[c for c in cols if c in cnn.columns]].to_string(
                index=False, float_format=lambda v: f"{v:.4f}"))
            print("\nmean (sd) over seeds:")
            print(cnn.groupby("mask_mode")[PERF + [f"skin_tone_{f}" for f in FAIR]]
                  .agg(["mean", "std"]).round(4).to_string())
            print("\n  NOTE: only cnn_frozen is matched to the ViG rows (frozen backbone).")
            print("  cnn_finetune is a stronger, UNMATCHED baseline -- report separately.\n")
        else:
            print("  no fov_cnn_*_seed* results yet.\n")

    print("=" * 74)
    print(f"COMPLETION STATUS -- recipe={args.recipe}")
    print("=" * 74)
    done = set(zip(frame.mask_mode, frame.seed)) if not frame.empty else set()
    missing = []
    for mode in modes:
        marks = []
        for seed in SEEDS:
            if (mode, seed) in done:
                marks.append(f"{seed}:ok")
            else:
                d = root / f"fov_{args.recipe}_{mode}_seed{seed}"
                marks.append(f"{seed}:{'running' if d.exists() else 'MISSING'}")
                missing.append((mode, seed))
        print(f"  {mode:<9} {'  '.join(marks)}")
    if missing:
        print(f"\n  {len(missing)} of {len(modes) * len(SEEDS)} not finished -- "
              "means below are over the finished runs only, do not quote them yet.")
    if frame.empty:
        print("\n  nothing to summarise.\n")
        return

    frame = frame[frame.mask_mode.isin(modes)].copy()
    frame["mask_mode"] = pd.Categorical(frame.mask_mode, [m for m in MODES if m in modes], ordered=True)
    frame = frame.sort_values(["mask_mode", "seed"])
    out = Path("outputs") / f"fov_{args.recipe}_summary.csv"
    frame.to_csv(out, index=False)

    print("\n" + "=" * 74)
    print("PER-SEED (quote this in the appendix; the paper table is the aggregate)")
    print("=" * 74)
    cols = ["mask_mode", "seed", "epoch"] + PERF + [f"skin_tone_{f}" for f in FAIR]
    print(frame[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n" + "=" * 74)
    print("AGGREGATE OVER SEEDS -- mean (sd)")
    print("=" * 74)
    for block, cols in (("performance", PERF),
                        ("skin tone", [f"skin_tone_{f}" for f in FAIR]),
                        ("age / sex", [f"{a}_{f}" for a in ("age_group", "sex") for f in FAIR])):
        present = [c for c in cols if c in frame.columns and frame[c].notna().any()]
        if not present:
            continue
        print(f"\n--- {block} ---")
        agg = frame.groupby("mask_mode", observed=True)[present].agg(["mean", "std"])
        print(agg.round(4).to_string())

    st = [f"skin_tone_{f}" for f in FAIR if f"skin_tone_{f}" in frame.columns]
    if st and "none" in set(frame.mask_mode):
        print("\n" + "=" * 74)
        print("PAIRED BY SEED vs mask_mode=none")
        print("  EOpp/EOdd: negative = fairer than none. PQD/worst_group_acc: positive = fairer.")
        print("=" * 74)
        base = frame[frame.mask_mode == "none"].set_index("seed")
        for mode in [m for m in modes if m != "none"]:
            sub = frame[frame.mask_mode == mode].set_index("seed")
            common = base.index.intersection(sub.index)
            if not len(common):
                continue
            d = {"n_seeds": len(common)}
            for c in PERF + st:
                d[c] = (sub.loc[common, c] - base.loc[common, c]).mean()
            print(f"  {mode:<9} " + "  ".join(f"{k}={v:+.4f}" if k != "n_seeds" else f"n={v}"
                                             for k, v in d.items()))

    print(f"\nwrote {out}")
    print("\nRemaining metrics (macro AUROC, sensitivity, specificity, PQD, per-group")
    print("recall) are not in test_results.json. For each finished run:")
    print(f"  python evaluate_checkpoints.py \\\n"
          f"      --checkpoint-dir {root}/fov_{args.recipe}_<mode>_seed<seed> \\\n"
          f"      --test-csv data/processed/isic2019/split_v6_fov/test.csv")


if __name__ == "__main__":
    main()
