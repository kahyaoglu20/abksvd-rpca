"""One visual style for every figure of both manuscripts.

Colors follow a fixed role, never the rank of a series: the verified loop V2 is always blue, the
unverified loop V0 orange, the online subspace baselines aqua, no feedback a neutral grey, the
oracle reference black. The three hues are the first three slots of a palette validated for
colour-vision deficiency on all pairs (CVD dE >= 9.2, normal-vision dE >= 24.0); aqua sits below
3:1 contrast on white, so every aqua mark carries a direct label.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE = "#2a78d6"       # V2 (verified loop) / predicted quantities
ORANGE = "#eb6834"     # V0 (unverified loop) / missed pixels
AQUA = "#1baf7a"       # online subspace baselines / false alarms
GREY = "#7a7974"       # no feedback / context
INK = "#0b0b0b"        # text, oracle reference
MUTED = "#52514e"      # secondary text, axes
GRID = "#e4e3df"

COLUMN = 3.45          # inches: IEEE column width (252 pt)
DOUBLE = 7.0           # inches: IEEE text width (516 pt), elsarticle preprint width ~6.3 in


def setup() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.5,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.4,
        "axes.axisbelow": True,
        "lines.linewidth": 1.1,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def save(fig, path) -> None:
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    plt.close(fig)
