"""Rebuilds the cuprate family-matched-vs-aggregate training comparison as a 2D point-and-interval plot.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_common import DIRECTION_COLORS, savefig  # noqa: E402
import matplotlib.pyplot as plt
import numpy as np

CELLS = [
    {"label": "Official $\\to$ SuperCon2\ncuprate-only training", "R2": 0.187,
     "lo": 0.027, "hi": 0.403, "color": "#2166ac"},
    {"label": "Official $\\to$ SuperCon2\naggregate (all-chemistry) training", "R2": 0.085,
     "lo": -0.095, "hi": 0.433, "color": "#92c5de"},
    {"label": "SuperCon2 $\\to$ Official\ncuprate-only training", "R2": 0.226,
     "lo": 0.117, "hi": 0.318, "color": "#b2182b"},
    {"label": "SuperCon2 $\\to$ Official\naggregate (all-chemistry) training", "R2": 0.343,
     "lo": 0.282, "hi": 0.395, "color": "#f4a582"},
]


def main():
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    y = np.arange(len(CELLS))[::-1]
    for yi, cell in zip(y, CELLS):
        err_lo = cell["R2"] - cell["lo"]
        err_hi = cell["hi"] - cell["R2"]
        ax.errorbar(cell["R2"], yi, xerr=[[err_lo], [err_hi]], fmt="o", markersize=10,
                    color=cell["color"], ecolor="black", elinewidth=1.6, capsize=5,
                    markeredgecolor="black", markeredgewidth=0.8)
        ax.text(cell["hi"] + 0.02, yi, f"{cell['R2']:.3f} [{cell['lo']:.3f}, {cell['hi']:.3f}]",
                va="center", fontsize=9.5)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([c["label"] for c in CELLS], fontsize=10)
    ax.set_xlabel("$R^2$, cuprate subset (95% source-level cluster-bootstrap CI)")
    ax.set_title("Cuprate transfer: family-matched vs. aggregate training")
    ax.set_xlim(-0.25, 0.65)
    ax.set_ylim(-0.7, 3.7)
    fig.tight_layout()
    savefig(fig, "fig_cuprate_matched.png")


if __name__ == "__main__":
    main()
