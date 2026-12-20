"""
Figure 1.1 -- the whole study on one page.

Most pipeline diagrams show a chain. The thing worth showing here is a fork: the
lesion mask feeds two destinations that the rest of the design treats as
independent. It supplies the node semantics the model consumes, and it defines
the peri-lesional ring the skin-tone label is measured on. That coupling is why
several claims in this thesis are stated as associations rather than effects,
and a diagram that drew the mask as a single arrow into the model would hide the
one structural fact a reader most needs.

Colour carries meaning: the mask pathway, the tone-measurement pathway, and the
independent variable each have their own, and everything else is neutral.

    python tools/figs/fig_overview.py --out thesis/figures/study_overview.pdf
"""
from __future__ import annotations

import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from _style import apply_style, INK, MUTED

MASK, TONE, IV, NEUTRAL = "#997700", "#882255", "#332288", "#44AA99"
BOX_FILL = "#f6f6f8"


def box(ax, x, y, w, h, text, edge=MUTED, fill=BOX_FILL, fs=7.2, lw=0.9, bold=False,
        text_color=INK):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.6,rounding_size=1.4",
                                linewidth=lw, edgecolor=edge, facecolor=fill, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=4,
            color=text_color, fontweight="bold" if bold else "normal", linespacing=1.45)
    return (x, y, w, h)


def arrow(ax, a, b, color=MUTED, lw=1.0, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, color=color, lw=lw,
                                 linestyle=ls, mutation_scale=9, zorder=2,
                                 shrinkA=1, shrinkB=3,
                                 connectionstyle=f"arc3,rad={rad}"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="thesis/figures/study_overview.pdf")
    args = ap.parse_args()

    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 8.8))
    # A left gutter carries the research-question tags so they cannot collide
    # with the pipeline, and a right gutter carries the two side notes.
    ax.set_xlim(-2, 134); ax.set_ylim(-8, 120); ax.set_axis_off()
    CX = 66                                    # centre line of the pipeline

    # ---------------------------------------------------------------- data
    box(ax, CX, 115, 66, 6,
        "ISIC 2019 — 25,331 dermoscopy images, 8 diagnoses, clinical metadata")
    box(ax, CX, 106, 56, 6,
        "lesion-disjoint 70 / 15 / 15 split   (no lesion spans two partitions)")
    arrow(ax, (CX, 112), (CX, 109))

    # ------------------------------------------------- mask pipeline (left)
    box(ax, 38, 94, 46, 8.5,
        "automated mask pipeline\nhair removal $\\rightarrow$ highlight suppression\n"
        "$\\rightarrow$ field of view $\\rightarrow$ Otsu $\\rightarrow$ Chan–Vese",
        edge=MASK, lw=1.3)
    arrow(ax, (52, 103), (44, 98.8), color=MASK, rad=0.15)

    box(ax, 38, 82, 36, 6.4,
        "binary mask per image\n$+$ geometric QC: $q$, $m_{\\mathrm{avail}}$", edge=MASK)
    arrow(ax, (38, 89.8), (38, 85.4), color=MASK)

    # ------------------------------------------------ visual pathway (right)
    box(ax, 98, 94, 40, 8.5,
        "ResNet-18, ImageNet-pretrained\nlayer4 fine-tuned at $10^{-5}$\n"
        "$7\\times7\\times512$ feature map")
    arrow(ax, (80, 103), (93, 98.6), rad=-0.15)

    box(ax, 98, 82, 34, 6.4, "49 visual tokens $\\mathbf{t}_i$\n(no pooling at $G = 7$)")
    arrow(ax, (98, 89.8), (98, 85.4))

    # -------------------------------------- the fork: mask also defines the ring
    box(ax, 24, 69, 40, 6.6,
        "peri-lesional ring\n$\\rightarrow$ ITA $\\rightarrow$ 6 tone groups $+$ unknown",
        edge=TONE, lw=1.3)
    arrow(ax, (28, 78.8), (24, 72.4), color=TONE, rad=0.1)

    # ------------------------------------------------ independent variable
    box(ax, 70, 55, 62, 10,
        "MASK-MODE GATE  —  the independent variable\n"
        "none $\\gamma\\!=\\!0$    raw $\\gamma\\!=\\!1$    "
        "hard_qc $\\gamma\\!=\\!m_{\\mathrm{avail}}$\n"
        "soft $\\gamma\\!=\\!\\sigma(g_\\theta([q,\\, m_{\\mathrm{avail}}]))$\n"
        "region block $\\mathbf{r}_i \\cdot \\gamma$",
        edge=IV, lw=1.7, fill="#eeeef6")
    arrow(ax, (46, 78.8), (58, 60.3), color=MASK, rad=-0.16)

    # ------------------------------------------------ graph assembly
    box(ax, 104, 68, 34, 6.6,
        "cosine-KNN edges, $k = 4$\nbuilt from $\\mathbf{t}_i$ alone")
    arrow(ax, (101, 78.8), (102, 71.4))

    box(ax, CX, 41, 62, 6.6,
        "node state  $\\mathbf{x}_i = \\mathrm{LN}\\;\\mathrm{GELU}\\;\\mathbf{W}"
        "[\\mathbf{t}_i \\Vert \\mathbf{h}_{\\mathrm{clin}} \\Vert \\mathbf{p}_i "
        "\\Vert \\mathbf{r}_i^{\\mathrm{gated}}]$")
    arrow(ax, (70, 49.8), (70, 44.4), color=IV)
    arrow(ax, (98, 64.6), (80, 44.4), rad=0.2)

    box(ax, CX, 30, 50, 6.6,
        "ViG encoder, 4 max-relative blocks, $D = 256$\n"
        "mean $+$ max pool $\\rightarrow$ 8 logits")
    arrow(ax, (CX, 37.6), (CX, 33.4))

    box(ax, CX, 19, 60, 6.6,
        "training: class-balanced sampler, cross-entropy,\n"
        "cosine $+$ warmup, 3 seeds, selection on validation macro-$F_1$")
    arrow(ax, (CX, 26.6), (CX, 22.4))

    # ------------------------------------------------ evaluation
    box(ax, 40, 6, 44, 8,
        "PREDICTIVE\naccuracy · balanced accuracy · macro-$F_1$\n"
        "macro AUROC · sensitivity · specificity")
    box(ax, 96, 6, 46, 8,
        "FAIRNESS\nEOpp · EOdd  (gaps, lower better)\n"
        "PQD · worst-group accuracy  (levels)", edge=TONE)
    arrow(ax, (58, 15.6), (44, 10.2), rad=0.14)
    arrow(ax, (76, 15.6), (92, 10.2), rad=-0.14)

    # the tone label reaches the evaluation and nothing else
    arrow(ax, (7, 65.7), (7, -4), color=TONE, ls=(0, (5, 3)), style="-")
    arrow(ax, (7, -4), (96, -4), color=TONE, ls=(0, (5, 3)), style="-")
    arrow(ax, (96, -4), (96, 1.7), color=TONE, ls=(0, (5, 3)))
    ax.text(11, 27, "the tone label enters\nthe evaluation only —\n"
                    "never the model, and\nnever the loss",
            fontsize=6.3, color=TONE, ha="left", va="center", linespacing=1.5)

    # ------------------------------------------------ the coupling, named
    ax.add_patch(FancyBboxPatch((99, 21), 36, 26,
                                boxstyle="round,pad=0.6,rounding_size=1.4",
                                linewidth=1.0, edgecolor=TONE, facecolor="#fdf4f7",
                                linestyle=(0, (3, 2)), zorder=1))
    ax.text(117, 34,
            "The mask forks.\n\nIt supplies what the model\nreads, and it defines where\n"
            "skin tone is measured — so\nmask quality and tone label\n"
            "are not independent\nobservations of an image.",
            fontsize=6.2, color=TONE, ha="center", va="center",
            linespacing=1.6, zorder=2)

    ax.text(122, 74, "so the mask cannot\nalter the topology",
            fontsize=6.3, color=MUTED, ha="center", va="center", linespacing=1.4)

    # ------------------------------------------------ research questions
    for y, tag, txt in ((88, "RQ2", "is mask quality\nassociated with\ninferred tone?"),
                        (49, "RQ1", "does the graph\nclassify, and\nwhat contributes?"),
                        (13, "RQ3", "does mask handling\nmove subgroup\nperformance?")):
        ax.text(-1, y, tag, fontsize=7.6, color=INK, fontweight="bold",
                ha="left", va="center")
        ax.text(-1, y - 5.2, txt, fontsize=6.1, color=MUTED, ha="left", va="center",
                linespacing=1.45)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.04)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
