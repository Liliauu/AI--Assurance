"""
The support reversal, drawn as a paired-seed slope plot.

Two panels, one per EOpp variant, over the same twelve runs. Within each panel
the ordering of the four mask strategies holds inside every seed; between the
panels it inverts. raw is a local maximum on the left and a local minimum on
the right, on all three seeds, and that is the whole figure.

Each panel carries its own y scale. The two metrics are averaged over different
class sets and live on different levels -- roughly 0.32-0.49 against 0.12-0.22
-- so a shared axis compresses the right panel into a quarter of the height and
makes the ordering, which is the finding, harder to read than the level
difference, which is stated numerically in the text. Two panels with two
labelled axes is small multiples, not a dual-axis plot: nothing here invites
reading a single point against two scales.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from _style import apply_style, finish, INK, MUTED

# outputs/metrics_final12.csv, columns skin_tone_EOpp and EOpp_sup.
# Order matches LABELS: none, raw, hard_qc, soft.
EOPP = {42:   [0.3369, 0.4263, 0.4268, 0.4945],
        123:  [0.3996, 0.4577, 0.3607, 0.4878],
        2024: [0.3224, 0.4314, 0.3271, 0.3590]}
EOPP_SUP = {42:   [0.2028, 0.1489, 0.2202, 0.1823],
            123:  [0.1815, 0.1760, 0.2139, 0.2133],
            2024: [0.2243, 0.1203, 0.1424, 0.2181]}
SEED_STYLE = {42: ("#332288", "o", "-"), 123: ("#44AA99", "s", "--"), 2024: ("#882255", "^", ":")}
LABELS = ["none", "raw", "hard_qc", "soft"]
RAW = 1                                   # index of the column that reverses

apply_style()
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"wspace": 0.30})

panels = (
    (axes[0], EOPP,     "(a) conventional EOpp",
     "all eight diagnoses",  "raw above none\non every seed"),
    (axes[1], EOPP_SUP, "(b) support-restricted EOpp ($\\tau = 20$)",
     "eligible cells only",  "raw below none\non every seed"),
)

for ax, data, title, sub, verdict in panels:
    lo = min(min(v) for v in data.values())
    hi = max(max(v) for v in data.values())
    pad = 0.16 * (hi - lo)

    # Band the reversing column so the eye lands on it in both panels without
    # the reader having to match x positions across the figure.
    ax.add_patch(Rectangle((RAW - 0.42, lo - pad), 0.84, (hi - lo) + 2 * pad,
                           facecolor="#f0eef7", edgecolor="none", zorder=0))

    for seed, vals in data.items():
        c, m, ls = SEED_STYLE[seed]
        ax.plot(range(4), vals, ls, color=c, marker=m, ms=5, lw=1.3,
                markeredgecolor="white", markeredgewidth=0.6, label=f"seed {seed}")

    ax.set_xticks(range(4)); ax.set_xticklabels(LABELS)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_ylabel("skin-tone equal-opportunity gap")
    ax.set_title(title, loc="left", pad=14, fontsize=9.5)
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=7.6, color=MUTED,
            ha="left", va="bottom")
    ax.grid(axis="x", visible=False)
    ax.margins(x=0.10)
    # The verdict in words, placed in whichever corner the lines vacate.
    ax.text(0.97, 0.04, verdict, transform=ax.transAxes, fontsize=7.4,
            color=INK, ha="right", va="bottom", linespacing=1.35)

axes[0].legend(loc="upper left", ncol=3, handlelength=1.8, columnspacing=1.0,
               fontsize=7.4, bbox_to_anchor=(0.0, -0.20), frameon=False)
finish(fig, "figures/fairness_slope.pdf")
