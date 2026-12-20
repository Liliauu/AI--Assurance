"""
Gap against level, under both variants of the gap.

Each point is one run. The vertical axis is worst-group accuracy -- a level,
identical in both panels. The horizontal axis is the equal-opportunity gap:
conventional on the left, support-restricted at tau = 20 on the right. The
desirable corner is the top left in both.

Drawing only the conventional gap, as an earlier version did, showed half the
chapter's argument: it put raw at the far right (widest gap) while raw holds the
highest floor, and left the reader to infer a trade-off that the support
restriction does not reproduce. With both panels the movement is the point --
raw crosses from the right edge to the left, the convolutional baseline moves
the other way, and the ordering by gap is not stable while the ordering by level
is.

All six configurations appear. The two controls are drawn in a separate hue
because they are not mask strategies.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
import numpy as np
from _style import apply_style, finish, MASK_ORDER, MASK_COLOR, MASK_MARK, MUTED, INK

# Per seed (42, 123, 2024): (conventional EOpp, EOpp_sup(20), worst-group acc).
# outputs/metrics_final12.csv, metrics_R7.csv, cnn_metrics.csv.
RUNS = {
    "none":    [(0.3369, 0.2028, 0.5882), (0.3996, 0.1815, 0.6405), (0.3224, 0.2243, 0.6078)],
    "raw":     [(0.4263, 0.1489, 0.6536), (0.4577, 0.1760, 0.6405), (0.4314, 0.1203, 0.6209)],
    "hard_qc": [(0.4268, 0.2202, 0.5752), (0.3607, 0.2139, 0.5817), (0.3271, 0.1424, 0.6013)],
    "soft":    [(0.4945, 0.1823, 0.5752), (0.4878, 0.2133, 0.5882), (0.3590, 0.2181, 0.6471)],
    "CNN baseline": [(0.4325, 0.2537, 0.5752), (0.3850, 0.2470, 0.6013), (0.3575, 0.2482, 0.5948)],
    "no msg passing": [(0.4335, 0.1554, 0.6013), (0.3816, 0.1495, 0.6601), (0.4387, 0.1702, 0.6078)],
}
CTRL_COLOR = {"CNN baseline": "#117733", "no msg passing": "#999933"}
CTRL_MARK  = {"CNN baseline": "P", "no msg passing": "X"}
COLOR = {**MASK_COLOR, **CTRL_COLOR}
MARK  = {**MASK_MARK,  **CTRL_MARK}
ORDER = MASK_ORDER + ["CNN baseline", "no msg passing"]

apply_style()
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.7), sharey=True,
                         gridspec_kw={"wspace": 0.07})

for ax, xi, xlabel, title in (
        (axes[0], 0, "conventional EOpp", "(a) gap over all eight diagnoses"),
        (axes[1], 1, "support-restricted EOpp ($\\tau=20$)",
         "(b) gap over eligible cells only")):
    for name in ORDER:
        pts = np.array(RUNS[name])
        c, m = COLOR[name], MARK[name]
        ax.scatter(pts[:, xi], pts[:, 2], s=26, c=c, marker=m, zorder=3,
                   edgecolors="white", linewidths=0.55, alpha=0.8)
        cx, cy = pts[:, xi].mean(), pts[:, 2].mean()
        ax.scatter([cx], [cy], s=130, facecolors="none", edgecolors=c,
                   linewidths=1.7, marker=m, zorder=4)
    # The direction note goes in the caption once, not twice across two axes
    # whose labels would then collide in the gutter.
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", pad=8, fontsize=9.5)
    # The corner both panels are read against.
    ax.text(0.02, 0.97, "desirable\ncorner", transform=ax.transAxes,
            fontsize=7, color=MUTED, ha="left", va="top", linespacing=1.3)

axes[0].set_ylabel("worst-group accuracy  (level; higher is better)")
axes[0].set_xlim(0.305, 0.515)
axes[1].set_xlim(0.105, 0.275)

# raw is the configuration that crosses; name it in both panels so the movement
# is legible without counting marker shapes.
for ax, xi in ((axes[0], 0), (axes[1], 1)):
    p = np.array(RUNS["raw"])
    ax.annotate("raw", (p[:, xi].mean(), p[:, 2].mean()),
                textcoords="offset points", xytext=(0, 13), ha="center",
                fontsize=8.5, weight="bold", color=MASK_COLOR["raw"], zorder=5)
    q = np.array(RUNS["CNN baseline"])
    ax.annotate("CNN", (q[:, xi].mean(), q[:, 2].mean()),
                textcoords="offset points", xytext=(0, -15), ha="center",
                fontsize=8.5, weight="bold", color=CTRL_COLOR["CNN baseline"], zorder=5)

handles = [plt.Line2D([], [], color=COLOR[n], marker=MARK[n], ls="none", ms=6,
                      markeredgecolor="white", markeredgewidth=0.5,
                      label=n.replace("_", "\\_")) for n in ORDER]
fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
           fontsize=7.6, handletextpad=0.35, columnspacing=1.1,
           bbox_to_anchor=(0.5, -0.14))
fig.text(0.5, -0.045, "lower is a smaller gap; the desirable corner is the top left of each panel",
         ha="center", fontsize=7.2, color=MUTED)
finish(fig, "figures/gap_vs_level.pdf")
