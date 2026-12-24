"""Rebuilds the family-breakdown figure as a horizontal forest plot with confidence intervals, sample sizes, and significance markers.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_common import DIRECTION_COLORS, savefig, family_label  # noqa: E402
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
MODELS = BASE / "models"


def main():
    df = pd.read_csv(MODELS / "family_holm_significance.csv")
    dir_label = {"official_to_supercon2": "Official $\\to$ SuperCon2",
                 "supercon2_to_official": "SuperCon2 $\\to$ Official"}
    df["sort_key"] = df["R2"]
    df = df.sort_values(["direction", "sort_key"], ascending=[True, False])
    df["row_label"] = df.apply(
        lambda r: f"{family_label(r['family'])} ({dir_label[r['direction']]})\n"
                  f"n={int(r['n_rows'])}, {int(r['n_unique_sources'])} sources", axis=1)

    XMIN, XMAX = -1.6, 1.3
    fig, ax = plt.subplots(figsize=(9, 9))
    y = np.arange(len(df))[::-1]
    for yi, (_, r) in zip(y, df.iterrows()):
        color = DIRECTION_COLORS[r["direction"]]
        is_robust = bool(r["significant_after_holm_0.05"]) and r["R2"] > 0
        marker = "o" if is_robust else "s"
        degenerate = (r["CI_lo"] < XMIN - 5) or (r["CI_hi"] > XMAX + 5) or (r["R2"] < XMIN)
        if degenerate:
            # CI (or even the point estimate) too extreme to plot on a
            # readable shared axis -- mark the point at the axis edge and
            # state the real value in text, rather than silently clipping
            # or distorting the shared scale for every other row.
            px = max(XMIN + 0.1, min(XMAX - 0.1, r["R2"]))
            ax.plot(px, yi, marker=marker, markersize=9, color=color,
                    markeredgecolor="black", markeredgewidth=0.7, alpha=0.55)
            ax.text(px, yi, "  CI too wide to display", va="center", ha="left" if px < 0 else "right",
                    fontsize=7.3, style="italic")
            ax.text(XMAX + 0.05, yi, f"point {r['R2']:.1f}", va="center", fontsize=7.8)
            continue
        err_lo = r["R2"] - r["CI_lo"]
        err_hi = r["CI_hi"] - r["R2"]
        ax.errorbar(r["R2"], yi, xerr=[[err_lo], [err_hi]], fmt=marker, markersize=9,
                    color=color, ecolor=color, elinewidth=1.4, capsize=4,
                    markeredgecolor="black", markeredgewidth=0.7,
                    alpha=1.0 if is_robust else 0.55)
        tag = "robust (Holm $p<0.05$)" if is_robust else "not robust"
        ax.text(max(r["CI_hi"], r["R2"]) + 0.05, yi, f"{r['R2']:.2f} [{r['CI_lo']:.2f}, {r['CI_hi']:.2f}], {tag}",
                va="center", fontsize=7.8)

    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(df["row_label"], fontsize=8.5)
    ax.set_xlabel("$R^2$ (novel test rows, best model, 95% source-level cluster-bootstrap CI)")
    ax.set_title("Cross-database transfer by superconductor family\n(circle = robust after Holm correction, square = not robust)")
    ax.set_xlim(XMIN, XMAX)
    fig.tight_layout()
    savefig(fig, "fig_family_breakdown.png")


if __name__ == "__main__":
    main()
