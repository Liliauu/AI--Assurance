"""
Figure 3.3 / Appendix -- what the learned soft gate actually learned.

The gate is a 33-parameter network over two inputs, so its response can be
plotted exhaustively rather than probed. That is the whole reason for choosing
a two-input gate, and it is what lets Section 5.2.3 distinguish two very
different explanations of the soft strategy's result: a gate that varies with
mask quality and happens not to serve subgroup parity, versus a gate that is
flat and never exercised quality-awareness at all.

The empirical density of q over the training split is shaded behind the curves,
because a response over a region of input space that never occurs is not
evidence of anything. raw and hard_qc appear as reference levels rather than
curves, since neither is a function of q.

    python tools/figs/fig_gate_curve.py \
        --checkpoints 'outputs/checkpoints/final_soft_*/best.pt' \
        --manifest data/processed/isic2019/fov_run/mask_manifest_fov.csv \
        --out thesis/figures/gate_response_curves.pdf
"""
from __future__ import annotations

import argparse
import glob as globmod
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.getcwd())

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from _style import apply_style, MUTED, INK

NAVY, TEAL, WINE, OCHRE = "#332288", "#44AA99", "#882255", "#997700"


def load_gate(path: str) -> nn.Sequential:
    """Rebuild g_theta from the stored graph_builder state dict.

    Only the mask_gate submodule is needed, so the backbone is not
    reconstructed -- this runs on CPU in a second and needs no images.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k.split("mask_gate.", 1)[1]: v
          for k, v in ck["graph_builder"].items() if k.startswith("mask_gate.")}
    if not sd:
        raise ValueError(f"{path} has no mask_gate: was it trained with --mask-mode soft?")
    gate = nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 1))
    gate.load_state_dict(sd)
    gate.eval()
    return gate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoints", required=True,
                    help="glob over best.pt files from soft runs")
    ap.add_argument("--manifest", default=None,
                    help="mask manifest, for the empirical density of q")
    ap.add_argument("--out", default="thesis/figures/gate_response_curves.pdf")
    args = ap.parse_args()

    paths = sorted(globmod.glob(args.checkpoints))
    if not paths:
        raise SystemExit(f"no checkpoints matching {args.checkpoints}")

    q = torch.linspace(0, 1, 301)
    apply_style()
    fig, ax = plt.subplots(figsize=(5.4, 3.4))

    # ---- where q actually lives ----
    # Drawn as a strip along the bottom rather than on a density axis: the
    # y-axis belongs to gamma, and a second scale on it would be the dual-axis
    # mistake. The strip only has to show where the curves are exercised.
    if args.manifest and os.path.exists(args.manifest):
        import pandas as pd
        vals = pd.read_csv(args.manifest)["mask_quality"].dropna().to_numpy()
        counts, edges = np.histogram(vals, bins=60, range=(0, 1))
        h = counts / counts.max() * 0.16 - 0.11          # strip occupies y in [-0.11, 0.05]
        centres = (edges[:-1] + edges[1:]) / 2
        ax.fill_between(centres, -0.11, h, step="mid", color="#dcdce6",
                        lw=0, zorder=1)
        p1, p99 = np.percentile(vals, [1, 99])
        ax.axvline(p1, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=2)
        ax.text(p1 - 0.012, 1.06, "1st pct", fontsize=6.3, color=MUTED,
                ha="right", va="center")
        ax.text(0.5, -0.155, "distribution of $q$ over the training split",
                fontsize=6.5, color=MUTED, ha="center", va="top",
                transform=ax.get_xaxis_transform())

    # ---- the learned response, one curve per seed, both availability settings ----
    for k, path in enumerate(paths):
        seed = os.path.basename(os.path.dirname(path)).rsplit("seed", 1)[-1]
        gate = load_gate(path)
        for avail, ls, alpha in ((1.0, "-", 1.0), (0.0, (0, (3, 2)), 0.55)):
            with torch.no_grad():
                g = torch.sigmoid(gate(torch.stack(
                    [q, torch.full_like(q, avail)], dim=-1))).squeeze(-1).numpy()
            lbl = f"soft, $m_{{\\mathrm{{avail}}}}={int(avail)}$" if k == 0 else "_nolegend_"
            ax.plot(q.numpy(), g, linestyle=ls, color=NAVY, lw=1.4, alpha=alpha,
                    zorder=4, label=lbl)

    # ---- the three fixed strategies ----
    # None of them is a function of q. raw and none ignore both inputs;
    # hard_qc is a function of the QC verdict alone, so it coincides with raw
    # where m_avail = 1 and with none where m_avail = 0. Drawing it as a step
    # in q would misstate the policy: hard QC is a conjunction of geometric
    # predicates, not a threshold on the quality score.
    ax.axhline(1.0, color=OCHRE, lw=1.6, zorder=3)
    ax.text(0.015, 1.03, "raw: $\\gamma = 1$ for both QC states",
            fontsize=7, color=OCHRE, va="bottom")
    ax.axhline(0.0, color=TEAL, lw=1.6, zorder=3)
    ax.text(0.985, 0.022, "none: $\\gamma = 0$ for both QC states",
            fontsize=7, color=TEAL, va="bottom", ha="right")

    # hard_qc drawn slightly inset so it is visible where it coincides with the
    # other two, using the same solid/dashed convention as the learned gate.
    ax.plot([0.30, 0.70], [1.0, 1.0], color=WINE, lw=2.6, alpha=0.75, zorder=3.5,
            solid_capstyle="butt", label="hard\\_qc, $m_{\\mathrm{avail}}=1$")
    ax.plot([0.30, 0.70], [0.0, 0.0], color=WINE, lw=2.6, alpha=0.75, zorder=3.5,
            linestyle=(0, (3, 2)), label="hard\\_qc, $m_{\\mathrm{avail}}=0$")
    ax.annotate("hard\\_qc: $\\gamma$ set by the QC verdict,\nnot by $q$",
                xy=(0.70, 0.0), xytext=(0.66, 0.30), fontsize=6.8, color=WINE,
                ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color=WINE, lw=0.6, alpha=0.6))

    ax.set_xlabel("continuous mask quality $q$")
    ax.set_ylabel("gate $\\gamma$ applied to the region block")
    ax.set_xlim(0, 1); ax.set_ylim(-0.20, 1.14)
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.10), fontsize=7)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.03)
    print(f"wrote {args.out}")

    # The numbers the discussion turns on, printed so they can be quoted.
    # Both settings of m_avail matter: under soft the loader surfaces
    # QC-failing masks, so m_avail=0 covers close to half the corpus, and the
    # gate's response there is what decides whether soft behaves like raw
    # (trust everything) or like hard_qc (withhold what failed).
    print()
    for path in paths:
        name = os.path.basename(os.path.dirname(path))
        gate = load_gate(path)
        line = f"  {name.rsplit('_seed', 1)[-1]:>5}: "
        for avail in (1.0, 0.0):
            with torch.no_grad():
                g = torch.sigmoid(gate(torch.stack(
                    [q, torch.full_like(q, avail)], dim=-1))).squeeze(-1).numpy()
            line += (f"m_avail={int(avail)}  gamma {g.min():.3f}-{g.max():.3f} "
                     f"(span {g.max() - g.min():.3f})   ")
        print(line)
    print("\n  raw applies gamma = 1 to every mask; hard_qc applies 0 to the "
          "47% that fail QC.")
    print("  A soft gate close to 1 at both settings of m_avail is behaving as raw, "
          "not as a\n  quality-aware compromise between the two.")


if __name__ == "__main__":
    main()
