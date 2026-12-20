"""Full-split diagnostic (not just a 16-sample panel): for every resolvable,
non-degenerate lesion mask in a csv, compute BOTH

  roi_bbox_area_ratio  -- the lesion's own raw bounding-box area / image area
                          (descriptive only: how big is the lesion itself)
  roi_crop_area_ratio  -- the FINAL crop's area / image area, i.e. the exact
                          square + roi_scale-expanded + boundary-clamped box
                          lesion_roi_box() returns and data_loader.py's
                          __getitem__ actually crops from the original-
                          resolution RGB image (the SAME function, imported
                          directly from data_loader.py -- not a second,
                          approximate reimplementation)
  roi_magnification    -- 1 / sqrt(roi_crop_area_ratio)

and flags "degenerate" ROIs by roi_crop_area_ratio >= --degenerate-threshold
-- NOT by the raw bbox ratio, since a modest raw bbox can still expand into a
near-full-image crop after square conversion + the roi_scale=1.25 expansion
(a bbox that looks "only" ~50% of the image can already be fully degenerate
once squared and expanded). evaluate() and data_loader.py's per-sample
roi_crop_area_ratio field use the identical definition, so there is exactly
one meaning of "degenerate ROI" across the whole codebase.

Also breaks each degenerate row down by which STAGE first pushed it over the
threshold (raw bbox already large / square conversion / roi_scale expansion
/ boundary clamp -- see the docstring on print_cause_breakdown for why the
last of these can never independently be the cause), and tallies per-
diagnosis-class support in each subgroup when --label-col is given.

CPU-only, no torch needed -- safe on the Myriad LOGIN node:

    python scripts/roi_occupancy_report.py \\
        --metadata-csv data/processed/isic2019/split_v6_fov/val.csv \\
        --mask-col mask_path --label-col label \\
        --mask-quality-col mask_quality --mask-available-col mask_available \\
        --roi-scale 1.25 --degenerate-threshold 0.8
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_loader import lesion_roi_box, parse_mask_available, parse_mask_quality  # noqa: E402


def resolve_mask_path(row: pd.Series, mask_col: str, mask_dir: str | None) -> str | None:
    value = row.get(mask_col)
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return None
    p = Path(str(value))
    if p.is_absolute() and p.exists():
        return str(p)
    if mask_dir is not None:
        candidate = Path(mask_dir) / p.name
        if candidate.exists():
            return str(candidate)
    return str(p) if p.exists() else None


def print_cause_breakdown(diag: pd.DataFrame, threshold: float, roi_scale: float) -> None:
    """Attributes each DEGENERATE row (roi_crop_area_ratio >= threshold) to
    the earliest stage, in the code's actual causal order, at which its area
    ratio first reaches the threshold:

      A. raw bbox already large:       bbox_ratio >= threshold
      B. square conversion:            bbox_ratio < threshold <= square_ratio
      C. roi_scale=1.25 expansion:     square_ratio < threshold <= scaled_ratio
                                        (scaled_ratio is UNCLAMPED -- computed
                                        without the image-boundary limit, so
                                        it can exceed 1.0)
      D. boundary clamp/shift:         scaled_ratio < threshold <= crop_ratio

    D is reported for completeness but is mathematically impossible: boundary
    handling in lesion_roi_box only ever shifts the box (area unchanged) or
    shrinks it to fit a too-small image (area decreases) -- it never
    increases area. So crop_ratio <= scaled_ratio always, meaning scaled_ratio
    < threshold implies crop_ratio < threshold too, and D's bucket must be
    empty. It is printed anyway (rather than assumed away) so a non-zero
    count here would itself be flagged as a bug worth investigating.
    """
    degenerate = diag["crop_ratio"] >= threshold
    sub = diag[degenerate]
    if len(sub) == 0:
        print("  no degenerate rows to break down.")
        return
    a = sub["bbox_ratio"] >= threshold
    b = (~a) & (sub["square_ratio"] >= threshold)
    c = (~a) & (~b) & (sub["scaled_ratio"] >= threshold)
    d = (~a) & (~b) & (~c)
    n = len(sub)
    print(f"  of {n} degenerate rows (roi_crop_area_ratio >= {threshold}):")
    print(f"    A. raw bbox already large (bbox_ratio >= {threshold}):            "
         f"{int(a.sum()):6d}  ({a.mean():.1%})")
    print(f"    B. square conversion pushes it over:                    "
         f"{int(b.sum()):6d}  ({b.mean():.1%})")
    print(f"    C. roi_scale={roi_scale:g} expansion pushes it over:                 "
         f"{int(c.sum()):6d}  ({c.mean():.1%})")
    print(f"    D. boundary clamp/shift pushes it over (see docstring --   "
         f"{int(d.sum()):6d}  ({d.mean():.1%})")
    print("       this should be exactly 0; a non-zero count means "
         "lesion_roi_box's boundary handling is increasing crop area, "
         "which would itself be a bug worth reporting.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--mask-col", default="mask_path")
    ap.add_argument("--mask-dir", default=None)
    ap.add_argument("--label-col", default=None,
                    help="diagnosis/label column -- if given, prints per-class support "
                         "within the degenerate vs normal subgroup")
    ap.add_argument("--mask-quality-col", default=None)
    ap.add_argument("--mask-available-col", default=None)
    ap.add_argument("--roi-scale", type=float, default=1.25)
    ap.add_argument("--degenerate-threshold", type=float, default=0.8,
                    help="FINAL roi_crop_area_ratio at/above this counts as a "
                         "'degenerate' (near-full-image) ROI -- NOT the raw bbox ratio")
    args = ap.parse_args()

    frame = pd.read_csv(args.metadata_csv)
    rows_out = []
    n_unresolved = n_unreadable = n_empty_mask = 0

    for _, row in frame.iterrows():
        mask_path = resolve_mask_path(row, args.mask_col, args.mask_dir)
        if mask_path is None:
            n_unresolved += 1
            continue
        try:
            with Image.open(mask_path).convert("L") as m:
                mask_arr = np.asarray(m) > 127
        except (FileNotFoundError, OSError):
            n_unreadable += 1
            continue
        ys, xs = np.nonzero(mask_arr)
        if ys.size == 0:
            n_empty_mask += 1
            continue
        h, w = mask_arr.shape
        image_area = float(w * h)
        bbox_w = int(xs.max()) - int(xs.min()) + 1
        bbox_h = int(ys.max()) - int(ys.min()) + 1
        bbox_ratio = (bbox_w * bbox_h) / image_area
        # Same waterfall as data_loader.py's actual code path, computed
        # explicitly here (rather than only calling lesion_roi_box once) so
        # print_cause_breakdown can see each intermediate stage:
        square_side = max(bbox_w, bbox_h)
        square_ratio = (square_side * square_side) / image_area
        scaled_side = args.roi_scale * square_side
        scaled_ratio = (scaled_side * scaled_side) / image_area  # UNCLAMPED -- can exceed 1.0
        box = lesion_roi_box(mask_arr, args.roi_scale, w, h)
        if box is None:
            n_empty_mask += 1
            continue
        crop_ratio = ((box[2] - box[0]) * (box[3] - box[1])) / image_area
        magnification = 1.0 / math.sqrt(crop_ratio) if crop_ratio > 0 else float("nan")

        # The project's EXISTING QC verdict (reusing parse_mask_available --
        # no new rule): None (no column, or unparseable) is treated as "does
        # not disallow", the same convention data_loader.py's
        # _qc_disallows_mask already uses everywhere else.
        qc_value = None
        if args.mask_available_col and args.mask_available_col in frame.columns:
            qc_value = parse_mask_available(row.get(args.mask_available_col))
        qc_pass = not (qc_value is not None and not qc_value)
        # mask_quality with the SAME fallback data_loader.py's
        # SkinLesionDataset uses: a real value if parseable, else 0.0 if QC
        # explicitly failed, else 1.0 (permissive default).
        q = None
        if args.mask_quality_col and args.mask_quality_col in frame.columns:
            q = parse_mask_quality(row.get(args.mask_quality_col))
        if q is None:
            q = 0.0 if (qc_value is not None and not qc_value) else 1.0
        g_zoom = 1.0 - math.sqrt(min(max(crop_ratio, 0.0), 1.0))
        effective_gate = (1.0 if qc_pass else 0.0) * min(max(q, 0.0), 1.0) * g_zoom

        entry = {"bbox_ratio": bbox_ratio, "square_ratio": square_ratio,
                "scaled_ratio": scaled_ratio, "crop_ratio": crop_ratio,
                "magnification": magnification, "qc_pass": qc_pass,
                "mask_quality_used": q, "g_zoom": g_zoom, "effective_gate": effective_gate}
        if args.label_col and args.label_col in frame.columns:
            entry["label"] = row.get(args.label_col)
        if args.mask_quality_col and args.mask_quality_col in frame.columns:
            entry["mask_quality"] = row.get(args.mask_quality_col)
        if args.mask_available_col and args.mask_available_col in frame.columns:
            entry["mask_available"] = row.get(args.mask_available_col)
        rows_out.append(entry)

    print(f"total rows in csv: {len(frame)}")
    print(f"  unresolved mask_path: {n_unresolved}")
    print(f"  unreadable/empty mask: {n_unreadable + n_empty_mask}")
    n = len(rows_out)
    print(f"  usable (roi_crop_area_ratio computed): {n}")
    print(f"  roi_available_fraction: {n / len(frame):.4f}")
    if not rows_out:
        sys.exit("no usable mask found -- nothing to report")

    diag = pd.DataFrame(rows_out)

    print()
    print("roi_bbox_area_ratio (raw lesion bbox, descriptive only):")
    br = diag["bbox_ratio"]
    print(f"  mean={br.mean():.4f}  median={br.median():.4f}  "
         f"p10={br.quantile(0.10):.4f}  p25={br.quantile(0.25):.4f}  "
         f"p75={br.quantile(0.75):.4f}  p90={br.quantile(0.90):.4f}  max={br.max():.4f}")

    print()
    print("roi_crop_area_ratio (FINAL crop -- square + roi_scale expansion + boundary "
         "clamp -- actually fed to the model):")
    cr = diag["crop_ratio"]
    print(f"  mean={cr.mean():.4f}  median={cr.median():.4f}  "
         f"p10={cr.quantile(0.10):.4f}  p25={cr.quantile(0.25):.4f}  "
         f"p50={cr.quantile(0.50):.4f}  p75={cr.quantile(0.75):.4f}  "
         f"p90={cr.quantile(0.90):.4f}  max={cr.max():.4f}")

    print()
    print("roi_magnification (= 1/sqrt(roi_crop_area_ratio)):")
    mag = diag["magnification"]
    print(f"  mean={mag.mean():.2f}x  median={mag.median():.2f}x  "
         f"p10={mag.quantile(0.10):.2f}x  p25={mag.quantile(0.25):.2f}x  "
         f"p50={mag.quantile(0.50):.2f}x  p75={mag.quantile(0.75):.2f}x  "
         f"p90={mag.quantile(0.90):.2f}x")

    degenerate = cr >= args.degenerate_threshold
    degenerate_old = br > args.degenerate_threshold  # the ORIGINAL (raw-bbox, ">") definition
    print()
    print(f"'degenerate' ROI, FINAL-crop definition (roi_crop_area_ratio >= "
         f"{args.degenerate_threshold}): {int(degenerate.sum())}/{n} = {degenerate.mean():.1%}")
    print(f"  for comparison, the ORIGINAL raw-bbox definition (roi_bbox_area_ratio > "
         f"{args.degenerate_threshold}) on this same data gives: "
         f"{int(degenerate_old.sum())}/{n} = {degenerate_old.mean():.1%}")

    print()
    print_cause_breakdown(diag, args.degenerate_threshold, args.roi_scale)

    print()
    qc = diag["qc_pass"]
    print(f"mask QC (project's EXISTING verdict -- reused via parse_mask_available, no new rule; "
         f"None/no --mask-available-col treated as pass, same convention as "
         f"_qc_disallows_mask elsewhere):")
    print(f"  n_qc_pass={int(qc.sum())} ({qc.mean():.1%})  n_qc_fail={int((~qc).sum())} "
         f"({(~qc).mean():.1%})")
    print()
    print(f"ROI fusion gate a_QC*q*g_zoom (models/cnn_vig_hybrid.py::forward -- the model's "
         f"ACTUAL selective-refinement gate, not just descriptive occupancy):")
    gz = diag["g_zoom"]
    eg = diag["effective_gate"]
    print(f"  g_zoom = 1-sqrt(roi_crop_area_ratio): mean={gz.mean():.4f}  median={gz.median():.4f}  "
         f"frac_zero={(gz == 0).mean():.1%}  frac_positive={(gz > 0).mean():.1%}")
    print(f"  effective_gate = a_QC*q*g_zoom: mean={eg.mean():.5f}  median={eg.median():.5f}  "
         f"frac_zero={(eg == 0).mean():.1%}")
    for bucket_name, sel in (("degenerate", degenerate), ("normal", ~degenerate)):
        if sel.sum() == 0:
            continue
        print(f"  [{bucket_name}] n={int(sel.sum())}  qc_pass_fraction={qc[sel].mean():.1%}  "
             f"mean_g_zoom={gz[sel].mean():.4f}  mean_effective_gate={eg[sel].mean():.5f}")

    if "label" in diag.columns:
        print()
        for bucket_name, sel in (("degenerate", degenerate), ("normal", ~degenerate)):
            counts = diag.loc[sel, "label"].value_counts().sort_index()
            print(f"diagnosis support in {bucket_name} subgroup (n={int(sel.sum())}):")
            for label, count in counts.items():
                print(f"    {label:8s} {count}")

    if "mask_quality" in diag.columns:
        mq = pd.to_numeric(diag["mask_quality"], errors="coerce")
        print()
        print("mask_quality by degenerate-ROI status (NaN = missing/unparseable in the csv):")
        for label, sel in (("degenerate", degenerate), ("normal", ~degenerate)):
            vals = mq[sel]
            n_missing = int(vals.isna().sum())
            valid = vals.dropna()
            if len(valid):
                print(f"  {label:10s} n={int(sel.sum()):5d}  missing={n_missing:5d}  "
                     f"mean={valid.mean():.4f}  median={valid.median():.4f}")
            else:
                print(f"  {label:10s} n={int(sel.sum()):5d}  missing={n_missing:5d}  (no valid values)")

    if "mask_available" in diag.columns:
        print()
        print("mask_available (QC verdict) by degenerate-ROI status:")
        avail = diag["mask_available"].astype(str).str.lower().isin(("1", "true", "t", "yes", "y"))
        for label, sel in (("degenerate", degenerate), ("normal", ~degenerate)):
            print(f"  {label:10s} n={int(sel.sum()):5d}  QC-pass fraction={avail[sel].mean():.1%}")


if __name__ == "__main__":
    main()
