"""
Figure 4.1 -- mask QC outcomes by inferred skin tone.

(a) Admission rate with Wilson intervals. The point is that the spread between
    groups is much larger than the uncertainty within any of them, and that the
    smallest group is not the one driving it.
(b) Mean against median quality per group. A paired dot rather than a
    distribution, because the manifest summary carries both statistics but not
    the full shape -- and because the gap between them is itself the finding:
    every measured group except brown has its median above its mean.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from _style import apply_style, wilson, finish, TONE_ORDER, MUTED

DATA = {                        # n, admission, mean q, median q
    "very_light":  (8427, 0.579, 0.860, 0.865),
    "light":       (3242, 0.749, 0.913, 0.985),
    "intermediate":(2213, 0.691, 0.899, 0.972),
    "tan":         (1859, 0.558, 0.868, 0.897),
    "brown":       (1316, 0.398, 0.831, 0.750),
    "dark":        ( 983, 0.691, 0.918, 1.000),
}
OVERALL, NAVY, TEAL, WINE = 0.532, "#332288", "#44AA99", "#882255"

apply_style()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0),
                               gridspec_kw={"width_ratios": [1.18, 1], "wspace": 0.10})
y = list(range(len(TONE_ORDER)))

# ---------------------------------------------------- (a) admission
for i, t in enumerate(TONE_ORDER):
    n, p, _, _ = DATA[t]
    lo, hi = wilson(round(p * n), n)
    ax1.plot([lo, hi], [i, i], color=MUTED, lw=1.3, solid_capstyle="round", zorder=2)
    ax1.plot(p, i, "o", color=NAVY, ms=6, zorder=3)
    # Group sizes are deliberately not annotated. The interval already carries
    # the precision they would convey, and printing them would publish the
    # corpus's skin-tone composition, which this thesis does not report.
ax1.axvline(OVERALL, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
ax1.text(OVERALL - 0.008, -0.62, f"overall {OVERALL:.3f}",
         fontsize=7, color=MUTED, ha="right", va="center")
ax1.set_yticks(y); ax1.set_yticklabels([t.replace("_", " ") for t in TONE_ORDER])
ax1.set_ylim(len(TONE_ORDER) - 0.4, -0.95)
ax1.set_xlim(0.30, 0.92)
ax1.set_xlabel("hard-gate admission rate")
ax1.set_title("(a) admission, 95% Wilson intervals", loc="left", pad=8)
ax1.grid(axis="y", visible=False)

# ---------------------------------------------------- (b) mean vs median q
for i, t in enumerate(TONE_ORDER):
    _, _, mean_q, med_q = DATA[t]
    inverted = med_q < mean_q
    ax2.plot([mean_q, med_q], [i, i], color=WINE if inverted else MUTED,
             lw=1.6 if inverted else 1.0, zorder=2)
    ax2.plot(mean_q, i, "o", color=TEAL, ms=5.5, zorder=3)
    ax2.plot(med_q,  i, "D", color=NAVY, ms=5.0, zorder=3)
ax2.set_yticks(y); ax2.set_yticklabels([])
ax2.set_ylim(len(TONE_ORDER) - 0.4, -0.95)
ax2.set_xlim(0.71, 1.03)
ax2.set_xlabel("continuous quality score $q$")
ax2.set_title("(b) mean and median $q$", loc="left", pad=8)
ax2.grid(axis="y", visible=False)

ax2.plot([], [], "o", color=TEAL, label="mean")
ax2.plot([], [], "D", color=NAVY, label="median")
ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=2,
           handletextpad=0.35, columnspacing=1.2)
ax2.text(0.845, 4, "median below mean", fontsize=7, color=WINE,
         ha="left", va="center")

finish(fig, "figures/qc_bias_by_skintone.pdf")
