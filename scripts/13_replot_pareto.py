"""
13_replot_pareto.py -- Pareto frontier, accuracy vs. compute cost, across
all 23 model families. No per-point text labels or leader lines (data
points plus a legend box are enough to tell models apart by category);
the frontier itself is drawn and shaded as a genuine 2D region -- the
achievable accuracy-vs-cost envelope -- not just a bare connecting line.
Reads only the existing pareto_complexity_timing.csv (official-to-SuperCon2
timing/accuracy table already computed); no model is refit.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (
    read_csv, savefig, MODEL_CATEGORY, CATEGORY_COLORS, CATEGORY_MARKERS,
)
import matplotlib.pyplot as plt
import numpy as np

df = read_csv("pareto_complexity_timing.csv").copy()
df["category"] = df["model"].map(MODEL_CATEGORY)

fig, ax = plt.subplots(figsize=(9, 7))

ymin, ymax = df["R2"].min() - 0.07, df["R2"].max() + 0.07
xmin, xmax = df["train_time_s"].min() * 0.6, df["train_time_s"].max() * 1.6

# The achievable accuracy-vs-cost region: for any given training-time
# budget, the frontier gives the best R2 actually reached by any of the
# 23 model families at or below that cost. Drawn as a genuine shaded 2D
# shape (a step boundary, not a smooth interpolation between models that
# don't actually exist in between), not just a bare line.
frontier = df[df["is_pareto_optimal"]].sort_values("train_time_s")
fx = np.concatenate([[xmin], frontier["train_time_s"].values, [xmax]])
fy = np.concatenate([[frontier["R2"].values[0]], frontier["R2"].values, [frontier["R2"].values[-1]]])
ax.fill_between(fx, ymin, fy, step="post", color="#9ecae1", alpha=0.35, zorder=1,
                label="Achievable region (Pareto frontier)")
ax.step(fx, fy, where="post", color="#2166ac", lw=2.0, zorder=2)

ax.axhline(0, color="gray", lw=1.0, ls=":", zorder=1)

for cat, sub in df.groupby("category"):
    ax.scatter(sub["train_time_s"], sub["R2"], s=100, marker=CATEGORY_MARKERS[cat],
               color=CATEGORY_COLORS[cat], edgecolor="black", linewidth=0.8,
               zorder=3, label=cat)

ax.set_xscale("log")
ax.set_xlabel("Training time (seconds, log scale)")
ax.set_ylabel("Novel-subset $R^2$ (Official SuperCon to SuperCon2)")
ax.set_title("Accuracy-vs-compute-cost Pareto frontier across all 23 model families")
ax.legend(frameon=False, loc="upper left", fontsize=9.5)
ax.set_ylim(ymin, ymax)
ax.set_xlim(xmin, xmax)
fig.tight_layout()
savefig(fig, "pareto_frontier.png")
print("Replotted pareto_frontier.png: shaded 2D frontier region, no leader-line labels.")
