"""
Figure 4.2 -- the architecture search, and why it ranks one factor and not seven.

Three metrics computed from the same predictions, plotted on one axis because
all three are proportions. One change separates R1 from the rest; after it the
three metrics cross repeatedly, which is the visual form of the rank
correlations quoted in the text and the reason the remaining steps are read as
noise rather than as an ordering.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from _style import apply_style, finish, MUTED, INK

RUNS   = ["R1", "R2", "R3", "R4", "R5", "R6", "R7"]
ACC    = [0.6191, 0.6784, 0.6716, 0.6680, 0.6876, 0.6677, 0.6915]
BAL    = [0.4626, 0.5118, 0.5279, 0.5471, 0.5194, 0.5407, 0.5287]
F1     = [0.4320, 0.5190, 0.5154, 0.5221, 0.5150, 0.5028, 0.5240]
STEP   = ["corrected edge\norientation", "+ layer4\nfine-tuning", "+ class-balanced\nsampling",
          "+ grid 7", "+ visual-only\nKNN", "+ conservative\naugmentation", "no message\npassing"]
SERIES = [("accuracy", ACC, "#332288", "o", "-"),
          ("balanced accuracy", BAL, "#44AA99", "^", "--"),
          ("macro-$F_1$ (selection)", F1, "#882255", "D", "-")]

apply_style()
fig, ax = plt.subplots(figsize=(7.2, 3.3))
x = range(len(RUNS))

ax.axvspan(-0.45, 0.5, color="#f2f2f2", zorder=0)
ax.text(-0.38, 0.700, "frozen\nbackbone", fontsize=7, color=MUTED, va="top")

for name, vals, c, m, ls in SERIES:
    lw = 1.8 if "macro" in name else 1.2
    ax.plot(x, vals, ls, color=c, marker=m, ms=5, lw=lw,
            markeredgecolor="white", markeredgewidth=0.6, label=name, zorder=3)
    ax.text(len(RUNS) - 0.85, vals[-1] + (0.008 if "accuracy" == name else -0.004),
            "", fontsize=7)

ax.annotate("", xy=(1, 0.5190), xytext=(0, 0.4320),
            arrowprops=dict(arrowstyle="->", color=INK, lw=1.0, shrinkA=6, shrinkB=6), zorder=4)
ax.text(0.52, 0.470, "$+0.087$", fontsize=8, color=INK, ha="left", va="center")
ax.text(0.52, 0.452, "the only step above noise", fontsize=7, color=MUTED,
        ha="left", va="center")

ax.set_xticks(list(x))
ax.set_xticklabels([f"{r}\n{s}" for r, s in zip(RUNS, STEP)], fontsize=6.8)
ax.set_ylabel("validation score")
ax.set_ylim(0.41, 0.72)
ax.set_xlim(-0.45, len(RUNS) - 0.55)
ax.grid(axis="x", visible=False)
ax.legend(loc="lower right", ncol=3, handlelength=2.0, columnspacing=1.4)
ax.axvspan(5.5, 6.5, color="#f7f4f6", zorder=0)
ax.text(6.0, 0.700, "control", fontsize=7, color=MUTED, va="top", ha="center")
finish(fig, "figures/architecture_search.pdf")
