"""
Separate the two effects the field-of-view correction had.

The rebuild changed both the mask and the inferred tone label, because ITA is
now measured over a peri-lesional ring restricted to the field of view. That
makes the headline "brown pass rate rose from 0.213 to 0.398" uninterpretable:
the brown group lost 861 images, so part of the rise is images leaving, not
masks improving.

This script holds the grouping fixed at the post-correction label and asks the
two questions separately:

  (1) Within a fixed group, did the mask itself get better?
  (2) Where did the reassigned images go, and were they the failing ones?

Usage:
    python check_fov_group_shift.py \
        --old-manifest data/processed/isic2019/full_mask_run_fixed/mask_manifest_ita_fixed.csv \
        --new-manifest data/processed/isic2019/fov_run/mask_manifest_fov.csv
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.getcwd())
import argparse

import pandas as pd

TONE_ORDER = ["very_light", "light", "intermediate", "tan", "brown", "dark", "unknown"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-manifest", required=True)
    parser.add_argument("--new-manifest", required=True)
    parser.add_argument("--id-col", default="image_id")
    args = parser.parse_args()

    old = pd.read_csv(args.old_manifest)
    new = pd.read_csv(args.new_manifest)
    keep = [args.id_col, "qc_skin_tone", "mask_available", "border_touch_ratio"]
    m = old[keep].merge(new[keep], on=args.id_col, suffixes=("_old", "_new"))
    print(f"matched {len(m)} images present in both manifests\n")

    print("=" * 72)
    print("(1) MASK EFFECT -- grouping held fixed at the post-correction label")
    print("=" * 72)
    print(f"{'tone (new label)':<18}{'n':>7}{'old mask':>11}{'new mask':>11}{'delta':>9}")
    for g in TONE_ORDER:
        sub = m[m.qc_skin_tone_new == g]
        if not len(sub):
            continue
        o, n = sub.mask_available_old.mean(), sub.mask_available_new.mean()
        print(f"{g:<18}{len(sub):>7}{o:>11.3f}{n:>11.3f}{n - o:>+9.3f}")
    o_all, n_all = m.mask_available_old.mean(), m.mask_available_new.mean()
    print(f"{'ALL':<18}{len(m):>7}{o_all:>11.3f}{n_all:>11.3f}{n_all - o_all:>+9.3f}")

    print("\nSame table, but restricted to images whose tone label did NOT move.")
    print("If the deltas here match the ones above, reassignment is not driving it.")
    stable = m[m.qc_skin_tone_old == m.qc_skin_tone_new]
    print(f"{'tone (stable)':<18}{'n':>7}{'old mask':>11}{'new mask':>11}{'delta':>9}")
    for g in TONE_ORDER:
        sub = stable[stable.qc_skin_tone_new == g]
        if not len(sub):
            continue
        o, n = sub.mask_available_old.mean(), sub.mask_available_new.mean()
        print(f"{g:<18}{len(sub):>7}{o:>11.3f}{n:>11.3f}{n - o:>+9.3f}")

    print("\n" + "=" * 72)
    print("(2) LABEL EFFECT -- where the reassigned images went")
    print("=" * 72)
    moved = m[m.qc_skin_tone_old != m.qc_skin_tone_new]
    print(f"{len(moved)} of {len(m)} images changed tone label ({len(moved)/len(m)*100:.1f}%)\n")
    xt = pd.crosstab(m.qc_skin_tone_old, m.qc_skin_tone_new)
    xt = xt.reindex(index=[t for t in TONE_ORDER if t in xt.index],
                    columns=[t for t in TONE_ORDER if t in xt.columns], fill_value=0)
    print("rows = old label, cols = new label")
    print(xt.to_string())

    print("\nWere the images that LEFT each group the failing ones?")
    print(f"{'old tone':<18}{'left n':>8}{'their old pass':>16}{'stayed pass':>14}")
    for g in TONE_ORDER:
        left = m[(m.qc_skin_tone_old == g) & (m.qc_skin_tone_new != g)]
        stay = m[(m.qc_skin_tone_old == g) & (m.qc_skin_tone_new == g)]
        if not len(left) and not len(stay):
            continue
        lp = left.mask_available_old.mean() if len(left) else float("nan")
        sp = stay.mask_available_old.mean() if len(stay) else float("nan")
        print(f"{g:<18}{len(left):>8}{lp:>16.3f}{sp:>14.3f}")

    print("\nBorder-touch of the images that became 'unknown', vs those that did not:")
    to_unk = m[(m.qc_skin_tone_old != "unknown") & (m.qc_skin_tone_new == "unknown")]
    rest = m[m.qc_skin_tone_new != "unknown"]
    print(f"  became unknown (n={len(to_unk)}): median old border = {to_unk.border_touch_ratio_old.median():.3f}")
    print(f"  stayed measured (n={len(rest)}): median old border = {rest.border_touch_ratio_old.median():.3f}")


if __name__ == "__main__":
    main()
