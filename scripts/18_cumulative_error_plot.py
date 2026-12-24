"""
18_cumulative_error_plot.py -- cumulative-frequency-of-error plot (empirical
CDF of absolute error), one curve per direction, best model per direction,
genuinely novel subset only. Pure post-processing of already-saved
predictions; no retraining.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from plot_common import read_csv, savefig, direction_label, DIRECTION_COLORS
import matplotlib.pyplot as plt

BEST = {"official_to_supercon2": "LightGBM", "supercon2_to_official": "SVR_RBF"}
FLAGGED = {
    "official_to_supercon2": pd.read_csv(
        Path(__file__).parent.parent / "models" / "v1_highT_flagged_official_to_supercon2.csv"),
    "supercon2_to_official": pd.read_csv(
        Path(__file__).parent.parent / "models" / "v1_highT_flagged_supercon2_to_official.csv"),
}


def audited_mask(df, direction):
    novel = ~df["in_other_db"].astype(bool)
    flagged_keys = set(zip(FLAGGED[direction]["reduced_formula"], FLAGGED[direction]["y_true"]))
    is_flagged = df.apply(lambda r: (r["reduced_formula"], r["y_true"]) in flagged_keys, axis=1)
    return novel & ~is_flagged


fig, ax = plt.subplots(figsize=(7.5, 6))
for direction, model in BEST.items():
    df = read_csv(f"preds_{direction}.csv")
    novel = audited_mask(df, direction)
    abs_err = np.abs(df.loc[novel, "y_true"].values - df.loc[novel, model].values)
    x = np.sort(abs_err)
    y = np.arange(1, len(x) + 1) / len(x) * 100
    ax.plot(x, y, color=DIRECTION_COLORS[direction], lw=2, label=f"{direction_label(direction)} ({model.replace('_', ' ')})")

ax.set_xlabel("Absolute error threshold (K)")
ax.set_ylabel("Cumulative percent of novel-subset predictions below threshold")
ax.set_title("Cumulative error-frequency, best model per direction, novel subset")
ax.set_xlim(0, 100)
for ref in [70, 90]:
    ax.axhline(ref, color="gray", lw=0.8, ls=":")
    ax.text(99, ref, f"{ref}%", fontsize=8.5, color="gray", va="bottom", ha="right")
ax.legend(frameon=True, edgecolor="black", fancybox=False, fontsize=9.5, loc="lower right")
fig.tight_layout()
savefig(fig, "fig_cumulative_error.png")
print("saved fig_cumulative_error.png")

# Also report the two reference percentiles as real numbers for the main text.
for direction, model in BEST.items():
    df = read_csv(f"preds_{direction}.csv")
    novel = audited_mask(df, direction)
    abs_err = np.abs(df.loc[novel, "y_true"].values - df.loc[novel, model].values)
    p70 = np.percentile(abs_err, 70)
    p90 = np.percentile(abs_err, 90)
    frac_under_10 = (abs_err < 10).mean() * 100
    frac_under_20 = (abs_err < 20).mean() * 100
    print(f"{direction} ({model}): 70th pct err={p70:.1f} K, 90th pct err={p90:.1f} K, "
          f"{frac_under_10:.1f}% under 10 K, {frac_under_20:.1f}% under 20 K")
