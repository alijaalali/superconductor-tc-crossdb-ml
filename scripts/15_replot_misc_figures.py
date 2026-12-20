"""
15_replot_misc_figures.py -- cheap re-renders (no model refit, no SHAP
recomputation) of several already-computed figures: the two SHAP
feature-importance bar charts with clean, underscore-free feature names;
the single-series learning curve in black; and the 3-panel PCA/t-SNE/UMAP
representation plot in a 2-then-1-centered layout. All read already-saved
CSVs in models/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from plot_common import read_csv, savefig, clean_feature_name, direction_label, DIRECTION_COLORS, panel_grid
import matplotlib.pyplot as plt

BEST_MODEL = {"official_to_supercon2": "LightGBM", "supercon2_to_official": "SVR (RBF, via KernelExplainer)"}

for direction in ["official_to_supercon2", "supercon2_to_official"]:
    df = read_csv(f"shap_importance_{direction}.csv").sort_values("mean_abs_shap", ascending=False)
    top = df.head(15).iloc[::-1]
    labels = [clean_feature_name(f) for f in top["feature"]]

    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(labels, top["mean_abs_shap"], color=DIRECTION_COLORS[direction])
    ax.set_xlabel("Mean |SHAP value| ($T_c$, K)")
    ax.set_title(f"{direction_label(direction)}\n{BEST_MODEL[direction]} SHAP importance (top 15)", fontsize=12)
    fig.tight_layout()
    savefig(fig, f"shap_importance_{direction}.png")

print("Replotted both SHAP importance figures with clean feature names.")

# Learning curve: a single series (official-to-SuperCon2 only) -> black,
# per the single-curve-figures-should-be-black convention, plus a clean
# (non-underscored) axis label/title.
lc = read_csv("learning_curve_official_to_supercon2.csv")
fig, ax = plt.subplots(figsize=(6.5, 5.2))
ax.errorbar(lc["train_fraction"], lc["novel_R2_mean"], yerr=lc["novel_R2_std"],
            marker="o", color="black", ecolor="black", capsize=3)
ax.set_xlabel("Fraction of Official SuperCon training sources used")
ax.set_ylabel(f"Novel-subset $R^2$ ({direction_label('official_to_supercon2')})")
ax.set_title("Does more training data close the cross-database gap?")
fig.tight_layout()
savefig(fig, "learning_curve_crossdb.png")
print("Replotted learning_curve_crossdb.png in black (single series).")

# Representation plot (PCA / t-SNE / UMAP): 3 panels -> two per row, the
# third centered in its own last row, each panel bigger than the earlier
# cramped 1x3 row.
repr_df = read_csv("representation_embeddings.csv")
fig = plt.figure(figsize=(9, 10.5))
axes = panel_grid(fig, 3)
db_colors = {"official": DIRECTION_COLORS["official_to_supercon2"], "supercon2": DIRECTION_COLORS["supercon2_to_official"]}
db_display = {"official": "Official SuperCon", "supercon2": "SuperCon2"}
for ax, (ex, ey, title) in zip(axes, [("pca1", "pca2", "PCA"), ("tsne1", "tsne2", "t-SNE"), ("umap1", "umap2", "UMAP")]):
    for db, color in db_colors.items():
        m = repr_df["database"] == db
        ax.scatter(repr_df.loc[m, ex], repr_df.loc[m, ey], s=8, alpha=0.4, color=color, label=db_display[db])
    ax.set_title(title, fontsize=13)
    ax.tick_params(labelsize=9.5)
axes[0].legend(fontsize=10, frameon=False)
fig.suptitle("Representation of the pooled composition space, colored by database", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
savefig(fig, "representation_pca_tsne_umap_by_database.png")
print("Replotted representation_pca_tsne_umap_by_database.png in a 2-then-1-centered layout.")
