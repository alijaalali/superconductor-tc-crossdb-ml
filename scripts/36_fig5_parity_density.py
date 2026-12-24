"""Rebuilds the predicted-vs-measured parity plot with a hexbin density underlay for the dominant overlapping-composition population, reducing overplotting.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_common import read_csv, savefig, model_label, DIRECTION_COLORS, DIRECTION_LABELS_ARROW, panel_grid  # noqa: E402
import matplotlib.pyplot as plt

DIRS = ["official_to_supercon2", "supercon2_to_official"]
BEST = {"official_to_supercon2": "LightGBM", "supercon2_to_official": "SVR_RBF"}


def main():
    fig = plt.figure(figsize=(7.5, 11))
    axes = panel_grid(fig, 2)
    for ax, d in zip(axes, DIRS):
        df = read_csv(f"preds_{d}.csv")
        model = BEST[d]
        y_true = df["y_true"].values
        y_pred = df[model].values
        novel = ~df["in_other_db"].astype(bool)

        lim = [min(y_true.min(), y_pred.min()) - 5, max(y_true.max(), y_pred.max()) + 5]
        hb = ax.hexbin(y_true[~novel], y_pred[~novel], gridsize=45, extent=lim + lim,
                        cmap="Greens", mincnt=1, bins="log", linewidths=0.1)
        ax.scatter(y_true[novel], y_pred[novel], s=6, alpha=0.35,
                   color=DIRECTION_COLORS[d], label="Genuinely novel composition",
                   edgecolors="none")
        ax.plot(lim, lim, color="black", lw=1.2, ls="--")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Measured critical temperature (K)")
        ax.set_ylabel("Predicted critical temperature (K)")
        ax.set_title(f"{DIRECTION_LABELS_ARROW[d]}\n{model_label(model)}")
        ax.legend(fontsize=9, loc="upper left", frameon=False)
        cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Overlapping-composition density (log count)", fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig_parity_scatter.png")


if __name__ == "__main__":
    main()
