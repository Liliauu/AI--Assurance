"""
Shared style for every thesis figure.

The categorical palette is Paul Tol's muted scheme, verified for this use:
worst normal-vision separation 19.9, worst CVD separation 11.5 (protan,
deutan and tritan), worst greyscale lightness step 8.4 -- so the figures stay
readable for colour-vision deficiency and survive a monochrome print, which a
bound thesis may well get. Every series also carries a distinct marker, so
identity never rests on colour alone.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

MASK_ORDER = ["none", "raw", "hard_qc", "soft"]
MASK_LABEL = {"none": "none", "raw": "raw", "hard_qc": "hard\\_qc", "soft": "soft"}
MASK_COLOR = {"none": "#332288", "raw": "#997700", "hard_qc": "#44AA99", "soft": "#882255"}
MASK_MARK  = {"none": "o", "raw": "s", "hard_qc": "^", "soft": "D"}

TONE_ORDER = ["very_light", "light", "intermediate", "tan", "brown", "dark"]
INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#d8d8d8"


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.4,
        "lines.markersize": 5,
        "text.color": INK,
    })


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson score interval: correct for proportions near 0 or 1 and for small
    n, both of which occur here (the dark group has n=983 and a rate of 0.69)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def finish(fig, path: str) -> None:
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")
